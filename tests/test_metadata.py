"""Embedded tags stay attached to the file report and the folder identity."""

import json

import numpy as np
import soundfile as sf
from mutagen.flac import FLAC
from mutagen.id3 import APIC, TIT2, TPE1, TXXX
from mutagen.wave import WAVE

from mscope.analysis.file import analyze_file
from mscope.decode.metadata import _number_pair, read_metadata
from mscope.reports.json_writer import dumps
from tests.signals import wide_highs
from tests.test_analysis import _config


def _write_flac(path) -> None:
    sample_rate = 48000
    t = np.arange(sample_rate) / sample_rate
    tone = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    sf.write(path, np.column_stack((tone, tone)), sample_rate, format="FLAC", subtype="PCM_16")


def test_track_pairs_keep_the_total():
    assert _number_pair("111") == (111, None)
    assert _number_pair("3/12") == (3, 12)
    assert _number_pair(["11/14"]) == (11, 14)
    assert _number_pair(None) == (None, None)


def test_flac_tags_land_in_the_report_summary_and_timeline(tmp_path):
    path = tmp_path / "sue.flac"
    _write_flac(path)
    audio = FLAC(path)
    audio["title"] = "Sue me"
    audio["artist"] = "Audrey Hobert"
    audio["album"] = "Who's the Clown?"
    audio["albumartist"] = "Audrey Hobert"
    audio["tracknumber"] = "11/14"
    audio["discnumber"] = "1"
    audio["date"] = "2026"
    audio["genre"] = "Pop"
    audio["isrc"] = "USXXX2600001"
    audio["composer"] = "Audrey Hobert"
    audio["musicbrainz_trackid"] = "11111111-1111-1111-1111-111111111111"
    audio["musicbrainz_releasetrackid"] = "22222222-2222-2222-2222-222222222222"
    audio["musicbrainz_albumid"] = "33333333-3333-3333-3333-333333333333"
    audio["musicbrainz_releasegroupid"] = "44444444-4444-4444-4444-444444444444"
    audio["musicbrainz_artistid"] = "55555555-5555-5555-5555-555555555555"
    audio["replaygain_track_gain"] = "-6.32 dB"
    audio["replaygain_track_peak"] = "0.988023"
    audio["vendor_weird"] = "keep me"
    audio.save()

    report = analyze_file(path, _config(include_timeline=True, lufs=False, timeline_seconds=0.5))
    meta = report["metadata"]
    assert meta["title"] == "Sue me"
    assert meta["artist"] == "Audrey Hobert"
    assert meta["album"] == "Who's the Clown?"
    assert meta["album_artist"] == "Audrey Hobert"
    assert meta["track"] == 11
    assert meta["track_total"] == 14
    assert meta["disc"] == 1
    assert meta["date"] == "2026"
    assert meta["genre"] == "Pop"
    assert meta["isrc"] == "USXXX2600001"
    assert meta["composer"] == "Audrey Hobert"
    assert meta["musicbrainz_recording_id"] == "11111111-1111-1111-1111-111111111111"
    assert meta["musicbrainz_track_id"] == "22222222-2222-2222-2222-222222222222"
    assert meta["musicbrainz_album_id"] == "33333333-3333-3333-3333-333333333333"
    assert meta["musicbrainz_release_group_id"] == "44444444-4444-4444-4444-444444444444"
    assert meta["musicbrainz_artist_id"] == "55555555-5555-5555-5555-555555555555"
    assert meta["replaygain_track_gain"] == "-6.32 dB"
    assert meta["replaygain_track_peak"] == "0.988023"
    assert meta["raw"]["vendor_weird"] == "keep me"
    assert "mutagen" in (meta["tags_source"] or "")
    assert report["summary"]["display"] == "Audrey Hobert — Sue me"
    assert report["summary"]["mid_percent"] == report["analysis"]["mid_percent"]
    assert report["timeline"]
    assert report["summary"]["timeline_windows"] == len(report["timeline"])
    encoded = dumps(report)
    json.loads(encoded)
    assert "NaN" not in encoded


def test_id3_vendor_frames_are_kept_and_pictures_are_not_inlined(tmp_path):
    path = tmp_path / "tagged.wav"
    wide_highs(path, seconds=0.5)
    audio = WAVE(path)
    audio.add_tags()
    audio.tags.add(TIT2(encoding=3, text="Sue me"))
    audio.tags.add(TPE1(encoding=3, text="Audrey Hobert"))
    audio.tags.add(TXXX(encoding=3, desc="MusicBrainz Track Id", text="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"))
    audio.tags.add(TXXX(encoding=3, desc="AUDREY_NOTE", text="section widen"))
    audio.tags.add(APIC(encoding=3, mime="image/jpeg", type=3, desc="cover", data=b"\xff\xd8\xff\xd9"))
    audio.save()

    meta = read_metadata(path)
    assert meta["title"] == "Sue me"
    assert meta["artist"] == "Audrey Hobert"
    assert meta["musicbrainz_recording_id"] == "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    assert meta["raw"]["TXXX:AUDREY_NOTE"] == "section widen"
    picture = meta["raw"]["APIC:"] if "APIC:" in meta["raw"] else meta["raw"].get("APIC")
    if picture is None:
        picture = next(value for key, value in meta["raw"].items() if key.startswith("APIC"))
    assert picture["binary"] is True
    assert picture["size_bytes"] == 4
    encoded = dumps(meta)
    assert "\\xff\\xd8" not in encoded
    assert "ffd8" not in encoded.lower()
