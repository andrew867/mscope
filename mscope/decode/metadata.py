"""Embedded media tags for file reports.

Mutagen is the primary reader. FFprobe is the fallback when Mutagen has no
tags, and a cross-check when both can read the file. Canonical fields are a
convenience. ``raw`` keeps every non-binary tag the container actually stored.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

_TEXT_FIELDS = {
    "title": ("title", "tit2", "©nam"),
    "artist": ("artist", "tpe1", "©art"),
    "album": ("album", "talb", "©alb"),
    "album_artist": ("albumartist", "album artist", "tpe2", "aart"),
    "date": ("date", "year", "tdrc", "tyer", "tdrl", "©day"),
    "genre": ("genre", "tcon", "©gen"),
    "isrc": ("isrc", "tsrc"),
    "composer": ("composer", "tcom", "©wrt", "©com"),
    "replaygain_track_gain": ("replaygain track gain", "txxx:replaygain track gain"),
    "replaygain_track_peak": ("replaygain track peak", "txxx:replaygain track peak"),
    "replaygain_album_gain": ("replaygain album gain", "txxx:replaygain album gain"),
    "replaygain_album_peak": ("replaygain album peak", "txxx:replaygain album peak"),
    "musicbrainz_recording_id": (
        "musicbrainz trackid",
        "musicbrainz track id",
        "txxx:musicbrainz track id",
    ),
    "musicbrainz_track_id": (
        "musicbrainz releasetrackid",
        "musicbrainz release track id",
        "txxx:musicbrainz release track id",
    ),
    "musicbrainz_artist_id": (
        "musicbrainz artistid",
        "musicbrainz artist id",
        "txxx:musicbrainz artist id",
    ),
    "musicbrainz_album_id": (
        "musicbrainz albumid",
        "musicbrainz album id",
        "txxx:musicbrainz album id",
    ),
    "musicbrainz_album_artist_id": (
        "musicbrainz albumartistid",
        "musicbrainz album artist id",
        "txxx:musicbrainz album artist id",
    ),
    "musicbrainz_release_group_id": (
        "musicbrainz releasegroupid",
        "musicbrainz release group id",
        "txxx:musicbrainz release group id",
    ),
    "musicbrainz_work_id": (
        "musicbrainz workid",
        "musicbrainz work id",
        "txxx:musicbrainz work id",
    ),
}

_TRACK_KEYS = ("tracknumber", "track", "trck")
_DISC_KEYS = ("discnumber", "disc", "tpos")


def read_metadata(path: str | Path) -> dict:
    path = Path(path)
    mutagen_raw, mutagen_error = _mutagen_raw(path)
    ffprobe_tags, ffprobe_error = _ffprobe_tags(path)
    mutagen_index = _index(mutagen_raw)
    ffprobe_index = _index(ffprobe_tags)
    fields = _canonical(mutagen_index)
    filled_from_ffprobe = _fill_gaps(fields, ffprobe_index)
    conflicts = _conflicts(fields, ffprobe_index, filled_from_ffprobe)
    mutagen_present = bool(mutagen_raw)
    ffprobe_present = bool(ffprobe_tags)
    if mutagen_present and ffprobe_present:
        source = "mutagen+ffprobe"
    elif mutagen_present:
        source = "mutagen"
    elif ffprobe_present:
        source = "ffprobe"
    else:
        source = None
    payload = {
        "title": fields["title"],
        "artist": fields["artist"],
        "album": fields["album"],
        "album_artist": fields["album_artist"],
        "track": fields["track"],
        "track_total": fields["track_total"],
        "disc": fields["disc"],
        "disc_total": fields["disc_total"],
        "date": fields["date"],
        "genre": fields["genre"],
        "isrc": fields["isrc"],
        "composer": fields["composer"],
        "musicbrainz_recording_id": fields["musicbrainz_recording_id"],
        "musicbrainz_track_id": fields["musicbrainz_track_id"],
        "musicbrainz_artist_id": fields["musicbrainz_artist_id"],
        "musicbrainz_album_id": fields["musicbrainz_album_id"],
        "musicbrainz_album_artist_id": fields["musicbrainz_album_artist_id"],
        "musicbrainz_release_group_id": fields["musicbrainz_release_group_id"],
        "musicbrainz_work_id": fields["musicbrainz_work_id"],
        "replaygain_track_gain": fields["replaygain_track_gain"],
        "replaygain_track_peak": fields["replaygain_track_peak"],
        "replaygain_album_gain": fields["replaygain_album_gain"],
        "replaygain_album_peak": fields["replaygain_album_peak"],
        "tags_source": source,
        "raw": mutagen_raw,
        "ffprobe": ffprobe_tags,
        "conflicts": conflicts,
        "mutagen_error": mutagen_error,
        "ffprobe_error": ffprobe_error,
    }
    return payload


def display_name(metadata: dict | None, filename: str | None) -> str:
    metadata = metadata or {}
    artist = metadata.get("artist")
    title = metadata.get("title")
    if artist and title:
        return f"{artist} — {title}"
    if title:
        return str(title)
    return filename or ""


def _canonical(index: dict) -> dict:
    fields = {name: _text(_lookup(index, aliases)) for name, aliases in _TEXT_FIELDS.items()}
    track, track_total = _number_pair(_lookup(index, _TRACK_KEYS))
    disc, disc_total = _number_pair(_lookup(index, _DISC_KEYS))
    fields["track"] = track
    fields["track_total"] = track_total
    fields["disc"] = disc
    fields["disc_total"] = disc_total
    return fields


def _fill_gaps(fields: dict, ffprobe_index: dict) -> set[str]:
    filled = set()
    for name, aliases in _TEXT_FIELDS.items():
        if fields.get(name) is not None:
            continue
        value = _text(_lookup(ffprobe_index, aliases))
        if value is None:
            continue
        fields[name] = value
        filled.add(name)
    if fields["track"] is None or fields["track_total"] is None:
        track, total = _number_pair(_lookup(ffprobe_index, _TRACK_KEYS))
        if fields["track"] is None and track is not None:
            fields["track"] = track
            filled.add("track")
        if fields["track_total"] is None and total is not None:
            fields["track_total"] = total
            filled.add("track_total")
    if fields["disc"] is None or fields["disc_total"] is None:
        disc, total = _number_pair(_lookup(ffprobe_index, _DISC_KEYS))
        if fields["disc"] is None and disc is not None:
            fields["disc"] = disc
            filled.add("disc")
        if fields["disc_total"] is None and total is not None:
            fields["disc_total"] = total
            filled.add("disc_total")
    return filled


def _conflicts(fields: dict, ffprobe_index: dict, filled_from_ffprobe: set[str]) -> list[dict]:
    found = []
    for name, aliases in _TEXT_FIELDS.items():
        if name in filled_from_ffprobe:
            continue
        other = _text(_lookup(ffprobe_index, aliases))
        current = fields.get(name)
        if current is None or other is None or current == other:
            continue
        found.append({"field": name, "mutagen": current, "ffprobe": other})
    for name, aliases in (("track", _TRACK_KEYS), ("disc", _DISC_KEYS)):
        if name in filled_from_ffprobe:
            continue
        other, _total = _number_pair(_lookup(ffprobe_index, aliases))
        current = fields.get(name)
        if current is None or other is None or current == other:
            continue
        found.append({"field": name, "mutagen": current, "ffprobe": other})
    found.sort(key=lambda item: item["field"])
    return found


def _mutagen_raw(path: Path) -> tuple[dict, str | None]:
    try:
        import mutagen
    except Exception as exc:
        return {}, f"mutagen is not installed ({exc})"
    try:
        audio = mutagen.File(path)
    except Exception as exc:
        return {}, str(exc)
    if audio is None:
        return {}, None
    tags = getattr(audio, "tags", None)
    raw = _raw_from_tags(tags)
    easy = _easy_tags(path)
    for key, value in easy.items():
        raw.setdefault(key, value)
    return raw, None


def _easy_tags(path: Path) -> dict:
    try:
        import mutagen

        audio = mutagen.File(path, easy=True)
    except Exception:
        return {}
    if audio is None or getattr(audio, "tags", None) is None:
        return {}
    raw = {}
    try:
        items = list(audio.tags.items())
    except Exception:
        return {}
    for key, value in items:
        plain = _plain(value)
        if plain is None:
            continue
        raw[str(key)] = plain
    return raw


def _raw_from_tags(tags) -> dict:
    if tags is None:
        return {}
    try:
        items = list(tags.items())
    except Exception:
        return {}
    raw = {}
    for key, value in items:
        name = str(key)
        if _is_binary_frame(value):
            raw[name] = _binary_marker(value)
            continue
        if hasattr(value, "text") and type(value).__module__.startswith("mutagen.id3"):
            raw[name] = _id3_text(value)
            continue
        plain = _plain(value)
        if plain is None:
            continue
        raw[name] = plain
    return dict(sorted(raw.items(), key=lambda item: item[0].lower()))


def _ffprobe_tags(path: Path) -> tuple[dict | None, str | None]:
    if shutil.which("ffprobe") is None:
        return None, "ffprobe not found"
    from mscope.decode.ffmpeg_backend import _subprocess_kwargs

    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format_tags:stream_tags",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        **_subprocess_kwargs(),
    )
    if completed.returncode != 0:
        detail = (completed.stderr or "").strip() or f"ffprobe exit {completed.returncode}"
        return None, detail
    try:
        import json

        payload = json.loads(completed.stdout or "{}")
    except Exception as exc:
        return None, f"ffprobe returned invalid JSON ({exc})"
    merged: dict = {}
    streams = payload.get("streams") or []
    if streams:
        for key, value in (streams[0].get("tags") or {}).items():
            plain = _plain(value)
            if plain is not None:
                merged[str(key)] = plain
    for key, value in ((payload.get("format") or {}).get("tags") or {}).items():
        plain = _plain(value)
        if plain is not None:
            merged[str(key)] = plain
    return dict(sorted(merged.items(), key=lambda item: item[0].lower())), None


def _index(raw: dict | None) -> dict:
    if not raw:
        return {}
    indexed = {}
    for key, value in raw.items():
        if isinstance(value, dict) and value.get("binary"):
            continue
        indexed[_norm(key)] = value
    return indexed


def _lookup(index: dict, aliases: tuple[str, ...]):
    for alias in aliases:
        value = index.get(_norm(alias))
        if value not in (None, "", []):
            return value
    return None


def _norm(key: str) -> str:
    return " ".join(key.strip().lower().replace("_", " ").replace("-", " ").split())


def _text(value) -> str | None:
    if value is None or isinstance(value, dict):
        return None
    if isinstance(value, (list, tuple)):
        parts = [piece for piece in (_text(item) for item in value) if piece]
        return "; ".join(parts) if parts else None
    text = str(value).strip()
    return text or None


def _number_pair(value) -> tuple[int | None, int | None]:
    text = _text(value)
    if text is None:
        return None, None
    # Joined multi-values are not a track number. Use the first tag only.
    head = text.split(";")[0].strip()
    if "/" in head:
        left, right = head.split("/", 1)
        return _int_token(left), _int_token(right)
    return _int_token(head), None


def _int_token(token: str) -> int | None:
    token = token.strip()
    if not token or not token.lstrip("-").isdigit():
        return None
    return int(token)


def _plain(value):
    if value is None:
        return None
    if isinstance(value, dict):
        return None
    if isinstance(value, bytes):
        return _decode_bytes(value)
    if type(value).__name__ == "MP4FreeForm":
        return _decode_bytes(bytes(value))
    if isinstance(value, (list, tuple)):
        items = [_plain(item) for item in value]
        items = [item for item in items if item not in (None, "")]
        if not items:
            return None
        if len(items) == 1:
            return items[0]
        return items
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float):
        return str(value)
    text = str(value).strip()
    return text or None


def _decode_bytes(value: bytes) -> str | dict:
    if not value:
        return None
    if len(value) > 256 or b"\x00" in value[:16]:
        return {"binary": True, "frame": "bytes", "mime": None, "desc": None, "size_bytes": len(value)}
    return value.decode("utf-8", errors="replace").strip() or None


def _is_binary_frame(value) -> bool:
    name = type(value).__name__
    if name in {"APIC", "PRIV", "GEOB", "MCDI", "SYLT", "POPM"}:
        return True
    return hasattr(value, "data") and not hasattr(value, "text") and isinstance(getattr(value, "data", None), (bytes, bytearray))


def _binary_marker(value) -> dict:
    data = getattr(value, "data", b"") or b""
    return {
        "binary": True,
        "frame": type(value).__name__,
        "mime": getattr(value, "mime", None),
        "desc": getattr(value, "desc", None) or None,
        "size_bytes": len(data),
    }


def _id3_text(frame):
    texts = [_plain(item) for item in getattr(frame, "text", [])]
    texts = [item for item in texts if item not in (None, "")]
    if not texts:
        return None
    return texts[0] if len(texts) == 1 else texts
