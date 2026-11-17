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

Progress stays in the source folder. Each finished track is appended to `mscope.status.jsonl`, one JSON object per line, and that line is flushed. `mscope.status.json` is the readable snapshot: it is written at the start, again every 100 tracks, and at shutdown. A rerun reads the journal after the snapshot, so a crash between those rewrites still skips finished tracks. Each entry stores the MScope version, formula version, analysis-parameter hash, canonical source path, size, modification time, status, report path, decoded-audio fingerprint, Chromaprint fingerprint, and error. A rerun skips a track only when all of those still match this build. An older formula or analyzer version is analyzed again. `--overwrite` analyzes every file again. Failed tracks are retried.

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

Correlation is `sum(L·R) / sqrt(sum(L²) sum(R²))`, without removing the mean. `+1` is identical polarity, `0` is decorrelated, and `-1` is equal and opposite.

Default bands are sub, bass, low-mid, mid, presence, brilliance, and air, from 20 Hz to 20 kHz. A band quieter than -60 dB relative to the full spectrum is left empty so FFT leakage is not reported as a musical band. Bass coherence is reported below 120, 250, and 500 Hz. Core-band retention (250 Hz–2 kHz and 500 Hz–4 kHz) and presence-band retention (2–6 kHz) describe spectral regions. They do not detect vocals.

Flags such as `STRONG ANTI-PHASE CONTENT` and `LOW-FREQUENCY SIDE ENERGY` use thresholds stored in the report. Change one with `--threshold lf-side-percent=5`.

Loudness, when enabled, is ITU-R BS.1770-style K-weighted LUFS. It stays in the dynamics section so it cannot be confused with Mid energy.

## Experimental index

The mono translation index is optional and labeled:

```text
EXPERIMENTAL — NOT A STANDARDIZED AUDIO METRIC
```

Formula version `0.1.0` mixes bass, core, and presence retention with penalties for negative correlation and low-frequency Side energy. It does not penalize energy above 6 kHz, so a file can score 100 and still raise `HIGH HF MONO LOSS`. The weights are provisional and are expected to change after listening tests. The raw measurements remain the result that matters. Disable the index with `--no-experimental`.

## Realtime path

```text
capture callback → bounded ring buffer → DSP worker → snapshot → terminal
```

The callback only copies samples into the ring. FFT, JSON, and Rich rendering run elsewhere. The display refreshes at 4–10 Hz and is not the analysis hop. The analysis hop is 100 ms. Instant correlation uses about 400 ms; the rolling figure uses about 3 seconds. `--duration` stops on analyzed audio time, quantized to that hop.

## Reports

Every report includes schema version `1.0`, the MScope version, the configuration, a SHA-256 of that configuration, the source SHA-256, sample rate, analyzed sample count, and the decoder name. Numbers are never `NaN` or `Infinity`. Missing values are JSON `null`.

File and batch reports also store a `summary` (identity plus the headline Mid/Side figures) and a `timeline` time series. `--no-timeline` skips the series. Embedded tags are read with Mutagen and cross-checked with FFprobe when it is on `PATH`. `metadata.raw` keeps every non-binary tag, including vendor fields the canonical list does not name. Picture frames are recorded as a size and MIME type, not the image bytes. Folder rankings include title, artist, and album alongside the filename.

The same file and the same configuration produce numerically equivalent measurements. `analyzed_at` is the only field that changes between repeats.

## Layout

```text
mscope/
  cli/        commands
  capture/    sounddevice and WASAPI loopback
  decode/     soundfile, ffmpeg, and embedded tags
  dsp/        matrix, energy, correlation, spectrum, phase, loudness
  analysis/   file, batch, realtime, aggregate
  reports/    schema and JSON
  ui/         Rich live view and plain text
```

Capture, decoding, DSP, reports, and the terminal stay separate so a native WASAPI backend can replace PyAudioWPatch without touching the measurements.
