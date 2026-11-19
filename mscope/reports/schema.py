"""JSON Schema for MScope 1.0 reports."""

from __future__ import annotations

from mscope import SCHEMA_VERSION

REPORT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://mscope.local/schema/report-1.0.json",
    "title": "MScope analysis report",
    "type": "object",
    "required": [
        "schema_version",
        "analyzer",
        "source",
        "analysis",
        "bands",
        "dynamics",
        "phase",
        "warnings",
        "configuration",
        "configuration_hash",
    ],
    "properties": {
        "schema_version": {"type": "string", "const": SCHEMA_VERSION},
        "analyzer": {
            "type": "object",
            "required": ["name", "version"],
            "properties": {
                "name": {"type": "string"},
                "version": {"type": "string"},
            },
        },
        "build": {
            "type": "object",
            "description": (
                "Provenance for the code that wrote this report: version, git commit, and whether "
                "the worktree was dirty. Optional. Absent on older reports. Not part of the "
                "configuration hash or batch resume."
            ),
            "properties": {
                "version": {"type": "string"},
                "git_commit": {"type": ["string", "null"]},
                "dirty": {"type": ["boolean", "null"]},
            },
        },
        "analyzed_at": {"type": "string"},
        "source": {
            "type": "object",
            "required": ["sample_rate", "channels", "analyzed_sample_count", "decoder"],
            "properties": {
                "kind": {"type": "string"},
                "path": {"type": ["string", "null"]},
                "sha256": {"type": ["string", "null"]},
                "audio_fingerprint": {
                    "type": "object",
                    "description": "Hash of the normalized decoded PCM, not the container bytes.",
                    "properties": {
                        "algorithm": {"type": "string"},
                        "value": {"type": "string"},
                        "sample_rate": {"type": "integer"},
                        "frames": {"type": "integer"},
                    },
                },
                "recording_fingerprint": {
                    "type": "object",
                    "description": "Chromaprint of the decoded audio. It groups recordings and does not collapse population statistics.",
                    "properties": {
                        "algorithm": {"type": "string"},
                        "fingerprint": {"type": ["string", "null"]},
                        "items": {"type": "integer"},
                        "error": {"type": ["string", "null"]},
                    },
                },
                "sample_accounting": {
                    "type": "object",
                    "description": "Offline analysis is synchronous and dropped_frames is 0. header_frame_count is exact for WAV, FLAC, and AIFF, and an estimate for MP3.",
                    "properties": {
                        "mode": {"type": "string"},
                        "decoded_frames": {"type": "integer"},
                        "analyzed_frames": {"type": "integer"},
                        "dropped_frames": {"type": "integer"},
                    },
                },
                "sample_rate": {"type": "integer"},
                "channels": {"type": "integer"},
                "duration_seconds": {"type": ["number", "null"]},
                "analyzed_sample_count": {"type": "integer"},
                "decoder": {"type": "string"},
            },
        },
        "analysis": {
            "type": "object",
            "required": [
                "mid_percent",
                "side_percent",
                "side_mid_db",
                "correlation",
                "mono_retention_percent",
            ],
            "properties": {
                "mid_percent": {"type": ["number", "null"]},
                "side_percent": {"type": ["number", "null"]},
                "side_mid_db": {"type": ["number", "null"]},
                "correlation": {"type": ["number", "null"]},
                "mono_retention_percent": {"type": ["number", "null"]},
            },
            "description": (
                "mono_retention_percent equals mid_percent. It is an energy fraction, not loudness. "
                "stereo_rms_dbfs, stereo_peak_dbfs, and mono_energy_delta_db are absolute levels. "
                "mono_energy_delta_db is 10 log10(E_M / stereo_energy), not the gain of a raw L+R sum."
            ),
        },
        "bands": {"type": "object"},
        "hypothesis_bands": {"type": "array"},
        "bass_coherence": {"type": "array"},
        "core_stability": {"type": "array"},
        "side_distribution": {"type": "object"},
        "dynamics": {"type": "object"},
        "phase": {"type": "object"},
        "experimental_mono_translation_index": {
            "type": ["object", "null"],
            "description": "EXPERIMENTAL — NOT A STANDARDIZED AUDIO METRIC",
        },
        "scbi": {
            "type": ["object", "null"],
            "description": "Current experimental SCBI. Optional. Absent on reports analyzed before SCBI 0.1.0. New reports use SCBI 0.3.2.",
        },
        "scbi_temporal": {
            "type": ["object", "null"],
            "description": "Phrase-scale bass diagnostics. Optional. Not part of the configuration hash.",
        },
        "scbi_programme": {
            "type": ["object", "null"],
            "description": "Slow programme statistics behind the current SCBI. Optional.",
        },
        "scbi_now": {
            "type": ["object", "null"],
            "description": "Latest hop spectral character. A fast diagnostic, not the SCBI.",
        },
        "scbi_v031": {
            "type": ["object", "null"],
            "description": "Frozen SCBI 0.3.1 beside SCBI 0.3.2. Not the current score.",
        },
        "scbi_legacy": {
            "type": ["object", "null"],
            "description": "SCBI 0.3.0 kept beside the current score for calibration. Not the current score.",
        },
        "low_frequency": {
            "type": ["object", "null"],
            "description": "Diagnostic 20-250 Hz measurements. Optional. Not part of the configuration hash.",
        },
        "loudness": {
            "type": ["object", "null"],
            "description": (
                "BS.1770-5 programme loudness and the selected profile's interpretation. "
                "Optional. Absent when loudness is disabled. Not part of the configuration hash. "
                "within_criterion is a numeric check, not a claim that the meter is certified. "
                "LUFS and LKFS are the same number. dBFS is sample peak. dBTP is true peak."
            ),
        },
        "mono_fold": {
            "type": ["object", "null"],
            "description": (
                "Descriptive frequency-dependent mono fold-down attenuation, built from the existing "
                "per-band measurements. pahf is the version-1 derived descriptor "
                "max(0, -mono_hf_minus_core_db) * mono_fold_slope_r2, taken from programme-integrated "
                "linear energy rather than an average of window values. "
                "pahf_v2 is a separate score, A + R + D, where A is absolute HF mono loss, "
                "R is version-1 PAHF, and D is the excess of the HF-delta p10 tail over A. "
                "That score is not a physical dB measurement. An older record may omit it. "
                "Supporting fields such as adjusted R², Spearman rho, HF-step, window "
                "percentiles, and high_resolution_bands describe the same measurement and are not part of the product. "
                "high_resolution_bands holds the 19 stored 1/3-octave rows behind the high-resolution fit. "
                "An older record may omit that array. "
                "Optional. Not a 0 to 100 index and not part of the configuration hash. "
                "Schema version stays 1.0."
            ),
        },
        "analysis_components": {
            "type": "object",
            "description": (
                "Whether spectral, mono fold, PAHF, loudness, and dynamics measurements are present. "
                "Optional on records written before this metadata existed. Not part of the configuration hash."
            ),
        },
        "metric_versions": {
            "type": "object",
            "description": (
                "Algorithm identity for PAHF, mono fold, the experimental score, and loudness. "
                "Optional on older records. A missing PAHF version is inferred as version 1 when the stored "
                "value matches that formula. Not part of the configuration hash."
            ),
        },
        "metadata": {
            "type": "object",
            "description": "Embedded media tags. Canonical fields are normalized. raw keeps every non-binary tag.",
            "properties": {
                "title": {"type": ["string", "null"]},
                "artist": {"type": ["string", "null"]},
                "album": {"type": ["string", "null"]},
                "album_artist": {"type": ["string", "null"]},
                "track": {"type": ["integer", "null"]},
                "disc": {"type": ["integer", "null"]},
                "date": {"type": ["string", "null"]},
                "genre": {"type": ["string", "null"]},
                "isrc": {"type": ["string", "null"]},
                "composer": {"type": ["string", "null"]},
                "tags_source": {"type": ["string", "null"]},
                "raw": {"type": "object"},
            },
        },
        "summary": {
            "type": "object",
            "description": "Identity plus the headline measurements stored beside the time series.",
        },
        "timeline": {"type": ["array", "null"]},
        "flags": {"type": "array"},
        "warnings": {"type": "array"},
        "configuration": {"type": "object"},
        "configuration_hash": {"type": "string"},
    },
    "description": (
        "Numbers are never NaN or Infinity. Unavailable values are null. "
        "Identical audio and configuration produce numerically equivalent measurements."
    ),
}


SUMMARY_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://mscope.local/schema/summary-1.0.json",
    "title": "MScope folder summary",
    "type": "object",
    "required": [
        "schema_version",
        "analyzed_at",
        "root",
        "configuration",
        "counts",
        "statistics",
        "rankings",
    ],
    "properties": {
        "schema_version": {"type": "string"},
        "analyzed_at": {"type": "string"},
        "root": {"type": "string"},
        "configuration": {"type": "object"},
        "configuration_hash": {"type": "string"},
        "build": {
            "type": "object",
            "description": (
                "Provenance for the code that wrote this summary. Per-file build, when present, "
                "is the code that measured that file. Not part of the configuration hash or batch resume."
            ),
        },
        "counts": {"type": "object"},
        "statistics": {"type": "object"},
        "scbi_summary": {
            "type": "object",
            "description": "experimental SCBI grouped by score version. Versions are never pooled. Reports without SCBI are counted separately.",
        },
        "rankings": {"type": "object"},
        "failures": {"type": "array"},
    },
}
