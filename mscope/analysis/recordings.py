"""Group exact audio streams with Chromaprint without collapsing them.

Population statistics count a decoded PCM hash once. A Chromaprint match is
only a link:

- exact_duplicate: same PCM hash. Counted once.
- probable_same_recording: Chromaprint matches, duration is close, and the
  MScope measurements are close. Grouped, and kept in the statistics.
  The summary counts these as alternate_encodes.
- master_variant: Chromaprint matches, but duration or the measurements
  differ. Analyzed and counted separately, and kept in the statistics.

The comparison is the AcoustID bit-error score used by Chromaprint clients
(maximum bit error 2, alignment window 120, same-fingerprint threshold 0.9).
See pyacoustid ``_match_fingerprints`` and AcoustID ``FINGERPRINT_MERGE_THRESHOLD``.
"""

from __future__ import annotations

import numpy as np

# AcoustID / Chromaprint client comparison. Not an MScope hash.
MAX_BIT_ERROR = 2
MAX_ALIGN_OFFSET = 120
SAME_RECORDING_SIMILARITY = 0.9
DURATION_TOLERANCE_SECONDS = 10.0
# 16 items is about 2 seconds of fingerprint after Chromaprint's startup delay.
MINIMUM_ITEMS = 16
PROBE_COUNT = 16
MINIMUM_PROBE_VOTES = 2
VARIANT_RULES = {
    "mid_percent": 1.5,
    "correlation": 0.03,
    "bass_250_mid_percent": 2.0,
    "core_retention_percent": 2.0,
    "stereo_rms_dbfs": 1.5,
}

_BIT_COUNTS = np.unpackbits(np.arange(256, dtype=np.uint8)).reshape(256, 8).sum(axis=1).astype(np.uint8)
# Three slices of each Chromaprint item. Two values within the AcoustID
# bit-error limit of 2 must share at least one unchanged slice.
_SEGMENT_SHIFTS = (0, 11, 22)
_SEGMENT_MASKS = (0x7FF, 0x7FF, 0x3FF)


def acoustid_similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Return AcoustID's Chromaprint similarity in the range 0 to 1."""
    first = np.asarray(left, dtype=np.uint32)
    second = np.asarray(right, dtype=np.uint32)
    if first.size == 0 or second.size == 0:
        return 0.0
    if first.size > second.size:
        first, second = second, first
    best = 0
    for offset in range(-MAX_ALIGN_OFFSET, MAX_ALIGN_OFFSET + 1):
        if offset >= 0:
            length = min(int(first.size), int(second.size) - offset)
            if length <= 0:
                continue
            block_a = first[:length]
            block_b = second[offset : offset + length]
        else:
            length = min(int(second.size), int(first.size) + offset)
            if length <= 0:
                continue
            block_a = first[-offset : -offset + length]
            block_b = second[:length]
        if block_a.size == 0 or block_a.size != block_b.size:
            continue
        matched = int(np.count_nonzero(_popcount(np.bitwise_xor(block_a, block_b)) <= MAX_BIT_ERROR))
        if matched > best:
            best = matched
    return best / float(first.size)


def recording_links(rows: list[dict]) -> dict:
    streams = _streams(rows)
    pairs = _candidate_pairs(streams)
    assigned: dict[int, dict] = {}
    for index, stream in enumerate(streams):
        matches = []
        for other, similarity in pairs.get(index, []):
            if other >= index:
                continue
            reasons = _variant_reasons(stream, streams[other])
            matches.append((other, similarity, reasons))
        matches.sort(key=lambda item: (-item[1], streams[item[0]]["relative_path"] or ""))
        alternate = next((item for item in matches if not item[2]), None)
        if alternate is not None:
            reference = streams[alternate[0]]
            assigned[index] = {
                "role": "probable_same_recording",
                "reference": reference["relative_path"],
                "reference_fingerprint": reference["audio_fingerprint"],
                "similarity": alternate[1],
                "reasons": [],
            }
            continue
        variant = next((item for item in matches if item[2]), None)
        if variant is not None:
            reference = streams[variant[0]]
            assigned[index] = {
                "role": "master_variant",
                "reference": reference["relative_path"],
                "reference_fingerprint": reference["audio_fingerprint"],
                "similarity": variant[1],
                "reasons": variant[2],
            }
            continue
        assigned[index] = {
            "role": "unique",
            "reference": stream["relative_path"],
            "reference_fingerprint": stream["audio_fingerprint"],
            "similarity": None,
            "reasons": [],
        }
    _resolve_alternate_chains(streams, assigned)
    roles = {}
    alternate_rows = []
    variant_rows = []
    for index, stream in enumerate(streams):
        info = assigned[index]
        roles[stream["audio_fingerprint"]] = info
        record = {
            "relative_path": stream["relative_path"],
            "audio_fingerprint": stream["audio_fingerprint"],
            "paths": stream["paths"],
            "duration_seconds": stream["duration_seconds"],
            "mid_percent": stream["row"].get("mid_percent"),
            "stereo_rms_dbfs": stream["row"].get("stereo_rms_dbfs"),
            "reference": info["reference"],
            "similarity": info["similarity"],
            "reasons": info["reasons"],
        }
        if info["role"] == "probable_same_recording":
            alternate_rows.append(record)
        elif info["role"] == "master_variant":
            variant_rows.append(record)
    alternate_rows.sort(key=lambda item: item["relative_path"] or "")
    variant_rows.sort(key=lambda item: item["relative_path"] or "")
    exact_unique = len(streams)
    alternate_count = len(alternate_rows)
    return {
        "algorithm": "chromaprint",
        "comparison": (
            "AcoustID Chromaprint similarity: popcount bit error <= 2, "
            "alignment offset <= 120 items, threshold 0.9"
        ),
        "same_recording_similarity": SAME_RECORDING_SIMILARITY,
        "duration_tolerance_seconds": DURATION_TOLERANCE_SECONDS,
        "minimum_items": MINIMUM_ITEMS,
        "variant_rules": dict(VARIANT_RULES),
        "note": (
            "Statistics and rankings count exact PCM hashes once. "
            "Chromaprint links alternate encodes and master variants but does not remove them. "
            "A remaster can share a Chromaprint with a different stereo image, so it stays in the population."
        ),
        "counts": {
            "exact_unique_audio": exact_unique,
            "recording_groups": exact_unique - alternate_count,
            "alternate_encodes": alternate_count,
            "master_variants": len(variant_rows),
        },
        "alternate_encodes": alternate_rows,
        "master_variants": variant_rows,
        "roles": roles,
    }


def _resolve_alternate_chains(streams: list[dict], assigned: dict[int, dict]) -> None:
    indexes = {stream["audio_fingerprint"]: index for index, stream in enumerate(streams)}

    def root(index: int, seen: set[int]) -> int:
        info = assigned[index]
        if info["role"] != "probable_same_recording" or index in seen:
            return index
        parent = indexes.get(info["reference_fingerprint"])
        if parent is None or parent == index:
            return index
        seen.add(index)
        return root(parent, seen)

    for index, stream in enumerate(streams):
        info = assigned[index]
        if info["role"] != "probable_same_recording":
            continue
        origin = root(index, set())
        if origin == index:
            info["role"] = "unique"
            info["reference"] = stream["relative_path"]
            info["reference_fingerprint"] = stream["audio_fingerprint"]
            info["reasons"] = []
            continue
        reasons = _variant_reasons(stream, streams[origin])
        info["reference"] = streams[origin]["relative_path"]
        info["reference_fingerprint"] = streams[origin]["audio_fingerprint"]
        if reasons:
            info["role"] = "master_variant"
            info["reasons"] = reasons


def _streams(rows: list[dict]) -> list[dict]:
    grouped: dict[str, dict] = {}
    for row in rows:
        fingerprint = row.get("audio_fingerprint")
        if not fingerprint:
            continue
        current = grouped.get(fingerprint)
        path = row.get("relative_path") or ""
        if current is None:
            grouped[fingerprint] = {
                "audio_fingerprint": fingerprint,
                "relative_path": path,
                "paths": [path],
                "duration_seconds": row.get("duration_seconds"),
                "row": row,
                "raw": _raw(row),
            }
            continue
        current["paths"].append(path)
        if path and (not current["relative_path"] or path < current["relative_path"]):
            current["relative_path"] = path
            current["duration_seconds"] = row.get("duration_seconds")
            current["row"] = row
            current["raw"] = _raw(row)
    streams = list(grouped.values())
    for stream in streams:
        stream["paths"] = sorted(path for path in stream["paths"] if path)
    streams.sort(key=lambda item: item["relative_path"] or "")
    return streams


def _raw(row: dict) -> np.ndarray:
    values = row.get("recording_fingerprint_raw") or []
    if not values:
        return np.zeros(0, dtype=np.uint32)
    return np.asarray(values, dtype=np.uint32)


def _candidate_pairs(streams: list[dict]) -> dict[int, list[tuple[int, float]]]:
    pairs: dict[int, list[tuple[int, float]]] = {index: [] for index in range(len(streams))}
    by_text: dict[str, list[int]] = {}
    usable = []
    for index, stream in enumerate(streams):
        raw = stream["raw"]
        text = (stream["row"].get("recording_fingerprint") or "") if raw.size >= MINIMUM_ITEMS else ""
        if raw.size < MINIMUM_ITEMS:
            continue
        usable.append(index)
        if text:
            by_text.setdefault(text, []).append(index)
    identical = set()
    for indexes in by_text.values():
        if len(indexes) < 2:
            continue
        for left in indexes:
            for right in indexes:
                if left >= right:
                    continue
                identical.add((left, right))
                pairs[right].append((left, 1.0))
                pairs[left].append((right, 1.0))
    postings: dict[tuple[int, int], list[tuple[int, int]]] = {}
    probes: dict[int, list[int]] = {}
    for index in usable:
        raw = streams[index]["raw"]
        positions = _probe_positions(int(raw.size))
        probes[index] = positions
        for position in positions:
            for key in _segment_keys(int(raw[position])):
                postings.setdefault(key, []).append((index, position))
    seen: set[tuple[int, int]] = set()
    for index in usable:
        raw = streams[index]["raw"]
        votes: dict[int, int] = {}
        for position in probes[index]:
            matched: set[int] = set()
            for key in _segment_keys(int(raw[position])):
                for other, other_position in postings.get(key, []):
                    if other >= index or abs(position - other_position) > MAX_ALIGN_OFFSET:
                        continue
                    matched.add(other)
            for other in matched:
                votes[other] = votes.get(other, 0) + 1
        for other, count in votes.items():
            if count < MINIMUM_PROBE_VOTES:
                continue
            pair = (other, index) if other < index else (index, other)
            if pair in identical or pair in seen:
                continue
            seen.add(pair)
            similarity = acoustid_similarity(streams[pair[0]]["raw"], streams[pair[1]]["raw"])
            if similarity < SAME_RECORDING_SIMILARITY:
                continue
            pairs[pair[0]].append((pair[1], similarity))
            pairs[pair[1]].append((pair[0], similarity))
    return pairs


def _segment_keys(value: int) -> tuple[tuple[int, int], ...]:
    value &= 0xFFFFFFFF
    return tuple(
        (segment, (value >> shift) & mask)
        for segment, (shift, mask) in enumerate(zip(_SEGMENT_SHIFTS, _SEGMENT_MASKS))
    )


def _probe_positions(size: int) -> list[int]:
    if size <= PROBE_COUNT:
        return list(range(size))
    step = max(1, size // PROBE_COUNT)
    return list(range(0, size, step))


def _variant_reasons(left: dict, right: dict) -> list[str]:
    reasons = []
    duration_left = left.get("duration_seconds")
    duration_right = right.get("duration_seconds")
    if duration_left is not None and duration_right is not None:
        delta = abs(float(duration_left) - float(duration_right))
        if delta > DURATION_TOLERANCE_SECONDS:
            reasons.append(f"duration delta {delta:.3f}s")
    for key, limit in VARIANT_RULES.items():
        first = left["row"].get(key)
        second = right["row"].get(key)
        if first is None or second is None:
            continue
        delta = abs(float(first) - float(second))
        if delta > limit:
            reasons.append(f"{key} delta {delta:.3f}")
    return reasons


def _popcount(values: np.ndarray) -> np.ndarray:
    raw = np.ascontiguousarray(values, dtype="<u4").view(np.uint8).reshape(values.shape + (4,))
    return _BIT_COUNTS[raw].sum(axis=-1)
