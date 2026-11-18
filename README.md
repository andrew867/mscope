# MScope

MScope is a local stereo translation and Mid/Side analyzer. It measures how much of a stereo signal lives in the coherent Mid component, where the Side component sits in the spectrum, and how much energy a conventional L+R mono fold keeps.

It is an analyzer only. It does not modify source audio, normalize it, or recommend mastering moves.

## Install on Windows

From PowerShell, in the checkout:

```powershell
cd C:\src\mscope
.\install.cmd
.\mscope.cmd version
.\mscope.cmd devices
.\mscope.cmd loopback
.\mscope.cmd file "C:\Music\song.flac"
```

`install.cmd` creates `.venv` with the `py -3` launcher and installs MScope into it. `mscope.cmd` runs that interpreter with UTF-8 turned on, which is what the dashboard needs in PowerShell. WASAPI loopback is installed with the package on Windows. `mscope live` reads an input device. `mscope loopback` reads what the default output is playing.

WAV, FLAC, AIFF, and OGG go through libsndfile. AAC and M4A need `ffmpeg` and `ffprobe` on `PATH`:

```powershell
winget install Gyan.FFmpeg
```

Open a new PowerShell window after winget so `PATH` includes them.

## Install on Linux

From the checkout:

```bash
./install.sh
mscope version
mscope batch "/path/to/audio" --report-dir .
```

`install.sh` creates `.venv`, installs MScope into it, and puts a `mscope` command in `~/.local/bin` so it runs from any directory. Open a new terminal if the current one does not see it yet. `./install.sh --system` also installs that command in `/usr/local/bin` for every account. `./mscope.sh` still runs the checkout in place. Loopback stays Windows-only; use `mscope live` for an input device.

WAV, FLAC, AIFF, and OGG go through libsndfile. AAC and M4A need `ffmpeg` and `ffprobe` on `PATH`. Chromaprint links need `libchromaprint`. The installer prints the package names when either one is missing. Exact PCM hashes still run without Chromaprint.

## Commands

```text
mscope version
mscope schema
mscope devices
mscope live --device 3
mscope loopback --device "Speakers"
mscope file "song.flac"
mscope file "song.flac" --timeline --json song.analysis.json
mscope batch "T:\downloads\complete\Music\Audio" --report-dir "C:\src\mscope-data"
mscope compare track-a.json track-b.json
```

`mscope file --json -` writes the report to stdout and the plain summary to stderr. Add `--plain` for a key-value summary with no Rich panel. `--dry-run` probes a file or lists a batch without analyzing.

Batch failures are recorded and do not stop the rest of the folder. Subfolders are scanned unless you pass `--no-recursive`.

Progress stays in the source folder. Each finished track is appended to `mscope.status.jsonl`, one JSON object per line, and that line is flushed. `mscope.status.json` is the readable snapshot: it is written at the start, again every 100 tracks, and at shutdown. A rerun reads the journal after the snapshot, so a crash between those rewrites still skips finished tracks. Each entry stores the MScope version, formula version, analysis-parameter hash, canonical source path, size, modification time, status, report path, decoded-audio fingerprint, Chromaprint fingerprint, and error. A rerun skips a track only when all of those still match the running analyzer. An older formula or analyzer version is analyzed again. The git `build` record is not one of those checks, so a new commit does not make finished tracks run again. `--overwrite` analyzes every file again. Failed tracks are retried.

File and batch analysis read the decoder to the end and measure every sample. They do not use the live capture ring buffer, so a slow transform cannot drop audio. Live capture can still report `buffer overruns` when the display falls behind; that count belongs to the capture session only. WAV, FLAC, and AIFF frame counts are exact, and a short decode fails the file. An MP3 frame count from libsndfile is `mpg123_length`, a header estimate that can run several seconds past the samples the decoder returns; that gap is recorded and the file is still analyzed.

The folder summary keeps every physical file. Two identifications are stored on each report:

- The exact fingerprint is a SHA-256 of the decoded PCM. Population statistics and rankings count each of those once. Same master, several folders: one population row. A different master stays separate.
- Chromaprint, from libchromaprint, links files that are probably the same recording. MScope does not invent its own perceptual hash, and it does not drop anything from the statistics because of one. `exact_duplicate` is the same decoded PCM and is safe to count once. `probable_same_recording` is a Chromaprint match with a close duration and close MScope measurements; the summary counts these as `alternate_encodes` and keeps them in the statistics. `master_variant` is a Chromaprint match whose duration, stereo image, level, or phase differs, so it is analyzed and counted on its own. Install libchromaprint before the full library run. On Windows that file is `chromaprint.dll`, normally beside `fpcalc.exe`; MScope searches that folder and `PATH`. On Linux it is `libchromaprint.so.1`. Without it, exact hashes still work and the Chromaprint field records the error.

The summary counts are `physical_files`, `successfully_read`, `exact_unique_audio`, `exact_duplicates`, `recording_groups`, `alternate_encodes`, `master_variants`, and `failed_files`.

Reports and `mscope-summary.json` go to `--report-dir`. When that option is omitted they go to a folder named `mscope` next to the status file. Point `--report-dir` at a local disk when the source is a network drive:

```powershell
.\mscope.cmd batch "T:\downloads\complete\Music\Audio" --report-dir "C:\src\mscope-data"
```

That writes `T:\downloads\complete\Music\Audio\mscope.status.json` on the share and the JSON reports under `C:\src\mscope-data`. Without `--report-dir`, the reports are in `T:\downloads\complete\Music\Audio\mscope`.

## What the numbers mean

For each sample, `M = (L + R) / 2` and `S = (L - R) / 2`. Raw sum and difference are reported separately because their energy is four times the normalized Mid and Side energy.

Energy is the mean square, `E_X = mean(X²)`.

```text
Mid %  = 100 * E_M / (E_M + E_S)
Side % = 100 * E_S / (E_M + E_S)
S/M dB = 10 log10(E_S / E_M)
```

Mono retention is that same Mid fraction, globally and in every band. It is the share of stereo energy that survives an L+R fold. It is not perceptual loudness, and it is not LUFS.

Correlation is `sum(L·R) / sqrt(sum(L²) sum(R²))`, without removing the mean. `+1` is identical polarity, `0` is decorrelated, and `-1` is equal and opposite. If either channel has no energy, correlation is null. A hard-left signal is that case: it is not given a fake coefficient, and it is not called phase cancellation just because it has Side energy.

```text
stereo energy     = (E_L + E_R) / 2 = E_M + E_S
RMS dBFS          = 10 log10(mean(x²))
peak dBFS         = 20 log10(max(|x|))
stereo peak dBFS  = 20 log10(max(max(|L|), max(|R|)))
crest factor dB   = stereo peak dBFS − stereo RMS dBFS
mono energy delta = 10 log10(E_M / stereo energy) = 10 log10(Mid% / 100)
```

Mono energy delta is the gap between the stereo energy and the Mid component. It is not the electrical gain of a raw `L+R` sum. `100%` Mid is `0 dB`, `90%` is about `-0.46 dB`, `80%` is about `-0.97 dB`, and `50%` is about `-3.01 dB`. A silent measurement is JSON `null` and the live screen shows `-inf`. An undefined ratio, such as correlation with one channel at zero, stays null and the screen shows `—`.

`stereo_peak_dbfs` is the same number as the existing `sample_peak_dbfs`.

Absolute band RMS, peak, energy, crest, relative level, and mono energy delta are measured on a 4th-order Butterworth bandpass of every sample in the measurement. Mid percent, Side percent, correlation, coherence, and phase stay on the Welch spectrum, so their formulas are unchanged. Relative band level is band stereo RMS minus full-band stereo RMS over those same samples. The filters are not a perfect split of the spectrum, so there is no "percent of the spectrum" field.

A `50%` Mid result at `-48 dBFS` is not the same event as `50%` Mid at `-18 dBFS`. The percentage says how the energy is split. The RMS says how much energy there is. Side energy by itself also does not say why the width exists: a hard-panned instrument, two decorrelated mics, and an inverted polarity all make Side energy for different reasons. These are engineering measurements, not a judgement of the mix.

Default bands are sub, bass, low-mid, mid, presence, brilliance, and air, from 20 Hz to 20 kHz. A band quieter than -60 dB relative to the full spectrum is left empty in the spectral Mid/Side percentages so FFT leakage is not reported as a musical band. Its absolute RMS is still reported. Bass coherence is reported below 120, 250, and 500 Hz. Core-band retention (250 Hz–2 kHz and 500 Hz–4 kHz) and presence-band retention (2–6 kHz) describe spectral regions. They do not detect vocals.

Flags such as `STRONG ANTI-PHASE CONTENT` and `LOW-FREQUENCY SIDE ENERGY` use thresholds stored in the report. Change one with `--threshold lf-side-percent=5`.

Loudness, when enabled, is ITU-R BS.1770-style K-weighted LUFS. It stays in the dynamics section so it cannot be confused with Mid energy.

## Experimental index

The mono translation index is optional and labeled:

```text
EXPERIMENTAL — NOT A STANDARDIZED AUDIO METRIC
```

Formula version `0.1.0` mixes bass, core, and presence retention with penalties for negative correlation and low-frequency Side energy. It does not penalize energy above 6 kHz, so a file can score 100 and still raise `HIGH HF MONO LOSS`. The weights are provisional and are expected to change after listening tests. The raw measurements remain the result that matters. Disable the index with `--no-experimental`.

## Experimental SCBI

SCBI is an experimental 0-100 index. A high value means substantial deep or low bass that is also spatially stable and strongly represented in the mono sum. It is not a standardized audio metric and it is not an overall rating of mix quality.

New files are scored with SCBI `0.3.0`. A report that already says `0.1.0` or `0.2.0` keeps that score. The analyzer does not reopen it. The versions are never averaged together.

SCBI `0.1.0` answered the spatial question once a track crossed a fairly easy presence ceiling on the existing `20–80 Hz` and `80–250 Hz` bands:

```text
presence = 0.65 * presence(20–80 Hz) + 0.35 * presence(80–250 Hz)
center   = weighted (Mid% / 100)
balance  = weighted (1 - |E_L - E_R| / (E_L + E_R))
phase    = weighted clamp((correlation + 1) / 2, 0, 1)
spatial  = center * (0.75 + 0.25 * balance) * (0.75 + 0.25 * phase)
SCBI     = clamp(100 * presence * spatial, 0, 100)
```

`0.1.0` presence floors and ceilings are `-30…-10 dB` for `20–80 Hz` and `-24…-8 dB` for `80–250 Hz`. A null correlation uses phase `0.5`. That is a missing measurement, not a phase-cancellation penalty.

SCBI `0.2.0` keeps that spatial term and replaces the presence term. Bass character is built from diagnostic slices that the `20–80 Hz` band was too wide to separate:

```text
20–40 Hz     deep sub
40–60 Hz     sub-bass
60–80 Hz     low-bass / punch transition
80–120 Hz    bass body / punch
120–250 Hz   upper bass
```

Those names describe the slices. They are not claimed psychoacoustic boundaries. The original `20–80 Hz` and `80–250 Hz` bands stay, because older reports and the spatial term still use them. The five slices are extra filters on the same hop. They are not a second pass over the 3 second window, and they are not part of the configuration hash.

The diagnostics sum slice energy. They do not average decibel values:

```text
deep_sub_relative_db  = RMS(E_20_40 + E_40_60) − full-band RMS
low_bass_relative_db  = RMS(E_60_80 + E_80_120) − full-band RMS
upper_bass_relative_db = RMS(E_120_250) − full-band RMS
deep_sub_vs_upper_bass_db = 10 log10(E_20_60 / E_120_250)
deep_sub_share = E_20_60 / E_20_250
sub_120_share  = E_20_120 / E_20_250
```

Raw integrated band energy is affected by bandwidth; energy density provides a second view when comparing differently sized frequency ranges. `deep_sub_density_vs_upper_bass_db` is that view for `20–60 Hz` against `120–250 Hz`. Density does not replace RMS.

```text
normalized = clamp((value − floor) / (ceiling − floor), 0, 1)
component  = normalized² * (3 − 2 * normalized)
bass_character =
      0.40 * deep_sub_presence
    + 0.30 * low_bass_presence
    + 0.20 * deep_sub_share_score
    + 0.10 * broad_lf_presence
SCBI = clamp(100 * bass_character * spatial, 0, 100)
```

`0.2.0` floors and ceilings live in `CHARACTER_ANCHORS`. That formula stays fixed.

SCBI `0.3.0` answers three questions at once: the bass is deep enough, it persists through the active programme, and it is spatially stable.

```text
deepest_sub_relative_db = relative level of 20–40 Hz
deepest_sub_share       = E_20_40 / E_20_120
deepest_sub_vs_sub_db   = 10 log10(E_20_40 / E_40_60)
lf_centroid_hz          = energy-weighted geometric center of 20–120 Hz
```

`20–40 Hz` has its own smoothstep term. It is not mandatory: a strong 45–55 Hz bass can still score. The provisional spectral weights are `0.30`, `0.20`, `0.25`, `0.15`, and `0.10` for deep-sub, deepest-sub, low-bass, deep-sub share, and broad low-frequency presence.

Each active 100 ms hop stores a spectral bass-character value. Full-band RMS at or above `-60 dBFS` is programme, with a 3 dB hysteresis before a drop counts as pause. Pause does not append a zero and does not age the history. Vocals without bass do append a low value, so the score declines through that passage instead of snapping to zero. The default history is 15 seconds of active programme. Under 3 seconds the score is null and marked warming. From 3 to 15 seconds the score is shown with a trailing `~`.

```text
temporal_persistence =
      0.35 * median(frame character)
    + 0.25 * p25(frame character)
    + 0.25 * occupancy_score
    + 0.15 * strong_occupancy_score
SCBI = clamp(100 * spectral_character * temporal_persistence * spatial, 0, 100)
```

Occupancy is the fraction of active hops whose frame character is at least `0.50`, and strong occupancy uses `0.65`. The occupancy map runs from `0.40` to `0.85`. A pure sub tone reaches a frame character near `0.70`, and the low-frequency filters ring into neighboring hops, so a lower strong threshold and a higher occupancy floor keep a short pulse from looking persistent. A file's reported score is the median of the valid rolling windows. The report also stores the window distribution, including the share of windows above 50, 70, 80, and 90. Pulse contrast is `p90` minus the median of hop `20–120 Hz` energy, converted to decibels after the percentile, and it stays a diagnostic.

During calibration, `scbi_legacy` stores the `0.2.0` score with `"role": "legacy"`. The current score is `scbi`. The live screen and the ordinary JSONL line show only `0.3.0`. `session.json` stores the `0.3.0` constants once. The calibration tool can still calculate `0.1.0` for comparison.

Silence in the full-band measurement makes SCBI null. Wide content above the bass bands does not reduce the score. Uniform gain does not move it.

The live screen shows `SCBI 63.4 EXP` on the levels line, or `SCBI 71.2 EXP ~` while the history is still filling. A terminal at least 100 columns wide also keeps one diagnostic line under it, for example `SUB 20-40 -18.2  40-60 -6.1  60-80 -7.4  SHARE 31%  OCC 58%  PULSE 7.2dB`. A narrower terminal omits that line. The line is reserved whenever the terminal is wide, so a flag does not change the panel height. Timeline windows still do not include SCBI or these absolute levels.

Batch summaries keep one distribution per SCBI version. A report with no score is counted in `reports_without_scbi`. A score with no version is counted in `reports_unversioned` and is not placed in any version.

To compare labeled files that are not in this tree, write a manifest of local paths and run:

```text
python tools/scbi_calibrate.py calibration.json --output scbi-calibration
```

```json
{
  "tracks": [
    {"path": "/audio/Housewife.flac", "label": "Housewife", "class": "positive"},
    {"path": "/audio/Adela.flac", "label": "Adela", "class": "positive"},
    {"path": "/audio/Jealous Type.flac", "label": "Jealous Type", "class": "positive"},
    {"path": "/audio/Flower in a Hurricane.flac", "label": "Flower in a Hurricane", "class": "pulse_bass"},
    {"path": "/audio/Sweet Talkin Woman.flac", "label": "Sweet Talkin' Woman", "class": "ordinary_bass"},
    {"path": "/audio/Nice to Meet Ya.flac", "label": "Nice to Meet Ya", "class": "ordinary_bass"},
    {"path": "/audio/I Knew You Were Trouble.flac", "label": "I Knew You Were Trouble", "class": "moderate_modern"}
  ]
}
```

The tool writes CSV and JSON for SCBI `0.1.0`, `0.2.0`, and `0.3.0`, including 5, 10, 15, 20, and 30 second integration windows. It does not invent a row when a path is missing. Replace the paths with the files on your machine. The class is a label for you. It does not change the score.

## Realtime path

```text
capture callback → bounded ring buffer → DSP worker → snapshot → terminal
                                      \
                                       immutable interval → bounded queue → writer thread → metrics.jsonl
```

The callback only copies samples into the ring. FFT, levels, JSON, and Rich rendering run elsewhere. The display refreshes at 4–10 Hz and is not the analysis hop. The analysis hop is 100 ms. Instant correlation uses about 400 ms; the rolling figure uses about 3 seconds. `--duration` stops on analyzed audio time, quantized to that hop.

The band table adds stereo RMS, stereo peak, and mono energy delta when the terminal is at least 88 columns. A narrower terminal keeps the compact Mid / Side / mono-retention / correlation table. One line under the table shows L, R, M, S, peak, crest, clips, `MTI`, and `SCBI`. The gaps widen on a wider terminal. At 100 columns or more, one low-frequency diagnostic line stays under that, including occupancy and pulse contrast. A warming SCBI keeps a trailing `~` on the levels line. The flag list keeps four rows, and the overrun line is always present, so the panel does not grow when a flag or a counter appears. Audio buffer overruns and dropped telemetry records are counted separately.

Disk logging is off unless you ask for it. `--log-dir` starts one session folder. `--log-interval` defaults to 1 second. `--label` is free-form text for the session and is not a station lookup.

```text
mscope loopback --log-dir C:\src\mscope-live --log-interval 1 --label "SXM Classic Vinyl"
mscope live --device 3 --log-dir ~/mscope-live --label "desk input"
```

A metrics line has this shape. Extra band fields from the file report are included too. Each line also carries compact `low_frequency` diagnostics and the current SCBI score. The calibration constants are written once in `session.json`, not on every line.

```json
{"schema_version":"1.0","type":"metrics","timestamp":"2026-11-17T22:13:27.123Z","elapsed_seconds":84.0,"interval_seconds":1.0,"sample_accounting":{"frames_analyzed_total":4032000,"audio_buffer_overruns_total":0,"telemetry_records_dropped_total":0,"telemetry_write_errors_total":0},"overall":{"mid_percent":86.1,"correlation":0.72,"stereo_rms_dbfs":-15.45,"stereo_peak_dbfs":-3.2,"crest_factor_db":12.25,"mono_energy_delta_db":-0.65},"bands":[{"name":"sub","low_hz":20,"high_hz":80,"stereo_rms_dbfs":-25.2,"stereo_peak_dbfs":-10.1,"relative_band_level_db":-9.8,"mid_percent":89.5,"side_percent":10.5,"mono_energy_delta_db":-0.48,"correlation":0.81}]}
```

Each session looks like this:

```text
mscope-live/20261117T221327Z-sxm-classic-vinyl/
  session.json
  metrics.jsonl
```

`session.json` is written at start and updated once at shutdown (`complete`, or `interrupted` after Ctrl-C). `metrics.jsonl` is append-only. Each line is one interval, computed only from the samples in that interval. Cumulative counters (`frames_analyzed_total`, `audio_buffer_overruns_total`, `telemetry_records_dropped_total`, `telemetry_write_errors_total`) are labeled as totals. The on-screen meters stay the 3 second rolling window and are not those one-second lines. On-screen band RMS and peak use that same window: each hop keeps the sums from the continuous band filters and drops hops that have scrolled off. The display does not filter the whole window again.

The DSP thread queues a record with `put_nowait`. The writer thread appends the line and flushes it. It does not `fsync` every record. If the queue is full, the record is dropped and the drop counter increments. Capture and analysis do not wait on the disk. Ctrl-C still stops the session, flushes the queued lines, and records `interrupted`. A writer error is counted on its own and does not change the audio analysis.

## Reports

Every report includes schema version `1.0`, the MScope version, the configuration, a SHA-256 of that configuration, the source SHA-256, sample rate, analyzed sample count, and the decoder name. Numbers are never `NaN` or `Infinity`. Missing values are JSON `null`.

Each new report also carries `build`: the analyzer version, the full git commit, and whether the worktree was dirty. That object says which code produced the measurement. It is not part of the configuration hash. Reports written before this field existed have no `build`; a batch leaves those tracks skipped and records null provenance for them. A folder summary's own `build` is the code that wrote the summary. A file row's `build` is the code that measured that file. `session.json` carries the same object for a live session. The one-second JSONL lines do not repeat it.

File and batch reports also store a `summary` (identity plus the headline Mid/Side figures) and a `timeline` time series. `--no-timeline` skips the series. Embedded tags are read with Mutagen and cross-checked with FFprobe when it is on `PATH`. `metadata.raw` keeps every non-binary tag, including vendor fields the canonical list does not name. Picture frames are recorded as a size and MIME type, not the image bytes. Folder rankings include title, artist, and album alongside the filename.

The same file and the same configuration produce numerically equivalent measurements. `analyzed_at` records when the report was written. `build` records the git commit. Neither field changes the measurements or which finished tracks a batch skips.

## Layout

```text
mscope/
  cli/        commands
  capture/    sounddevice and WASAPI loopback
  decode/     soundfile, ffmpeg, and embedded tags
  dsp/        matrix, energy, levels, correlation, spectrum, phase, loudness
  analysis/   file, batch, realtime, aggregate
  reports/    schema and JSON
  ui/         Rich live view and plain text
```

Capture, decoding, DSP, reports, and the terminal stay separate so a native WASAPI backend can replace PyAudioWPatch without touching the measurements.
