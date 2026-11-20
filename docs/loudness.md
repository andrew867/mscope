# Programme loudness

MScope measures loudness. It does not normalize audio, and a number near a published target is not a certification and not a regulatory finding.

## Documents

The DSP follows ITU-R BS.1770-5 (11/2023), Annex 1 and Annex 2.

- Annex 1 covers up to five main channels. Left, right, and centre use weight 1.0. The surround channels use weight 1.41. The LFE is not a full-weight programme channel, so its weight is 0.
- Annex 3 and Annex 4, immersive and object-based layouts, are not implemented.
- The stereo and mono algorithm matches BS.1770-4 on the points that did not change: the K-weighting, the 400 ms gating block, the absolute gate of -70 LKFS, and the relative gate of -10 LU.

EBU R 128 v5.0 (2023), EBU Tech 3341 (EBU Mode), and EBU Tech 3342 (loudness range) supply the EBU profile. The published programme target is -23.0 LUFS. The ordinary linear-PCM true-peak limit is -1 dBTP. The file tolerance used here is ±0.2 LU. Live programmes use ±1.0 LU. The old short-form figure of ±0.5 LU is not the programme tolerance.

ATSC A/85:2026-07 supplies the broadcast defaults used when no other arrangement is specified: -24 LKFS and -2 dBTP. LKFS and LUFS are the same number. This profile keeps the ATSC name. Dialogue gating is not implemented. A full-programme measurement is labeled as one. The architecture records `dialogue_gating` as `not_applied` on the measurement and `unavailable` when an ATSC profile is asking a question this build cannot answer.

NAB and CALM are aliases of that ATSC broadcast profile. They are not a second algorithm. NAB CALM points at BS.1770 and A/85. A measurement near -24 LKFS is not presented as regulatory compliance.

The ATSC streaming preset accepts an alignment from -27 to -23 LKFS and defaults to -24. It is a delivery alignment. It is not an A/85 broadcast result, including when the number is -24.

The ITU profile reports the BS.1770-5 measurement and has no target. Its default meter reference of -23 LUFS is only where 0 LU is drawn.

No commercial streaming service is hardcoded as a standard.

## What is independent

- The loudness profile selects terminology, the published default alignment, the default meter reference, the default display range, and whether a standards criterion can apply.
- The alignment level is the number the programme is compared with. Its source is `standard`, `explicit`, or `none`.
- The meter reference is the level that reads 0 LU. Changing it does not change the absolute delta against the alignment.
- The display range is EBU +9 (-18 LU to +9 LU), EBU +18 (-36 LU to +18 LU), or a custom span. It does not change the measurement.

A custom alignment is never labeled EBU R 128 or ATSC A/85 compliance. `standard_criterion.applies` is true only for an EBU, ATSC, NAB, or CALM profile whose alignment and true-peak limit are that profile's published values. The streaming preset never sets it. A house profile requires an explicit alignment and never claims a standard. The ITU profile has no target, so its status is `no_target`.

The words used are "implements" and "targets". `within_criterion` means the programme numbers sit inside the published numeric limits. It does not mean the meter is BS.1770, EBU Mode, R 128, or ATSC certified. Every record carries that note.

EBU file status is `within_criterion` when the absolute delta is at most 0.2 LU and the true peak is at most -1 dBTP. It is `within_live_tolerance` when the peak is inside the limit and the delta is outside 0.2 LU but inside 1.0 LU. Otherwise it is `outside_criterion`. Missing integrated loudness is `incomplete`.

The ATSC numeric check uses -24 LKFS and -2 dBTP. The ±2 LU window is the historical A/85 short-form allowance. It is labeled as a target check, not a certification, because this build did not re-verify every clause of the 2026 document. Dialogue gating is not applied.

## Measurements

Live, file, and batch use one streaming meter.

- Momentary (M): ungated 400 ms, updated every 100 ms.
- Short-term (S): ungated 3 s, updated every 100 ms.
- Integrated (I): gated from the start of the measurement to now. `rolling_10s_lufs` and `rolling_30s_lufs` are gated windows. They are not Integrated.
- Ungated integrated, the absolute gate, the calculated relative gate, maximum and minimum M and S, and the minimum M and S that sit above the absolute gate.
- Loudness range (LRA) from Tech 3342. The value is shown before 60 s and marked unstable until then. It is null when fewer than two short-term values survive the gates.
- Sample peak in dBFS, per channel and global. True peak in dBTP, per channel and global.
- True-peak headroom is 0 minus the true peak. Sample-peak headroom is the same idea for the sample peak.
- Counts of true-peak excursions above 0, -1, and -2 dBTP. A stereo sample that crosses the line once is one programme event. Splitting the buffer does not count it again.
- Inter-sample overshoot is true peak in dBTP minus sample peak in dBFS. A sample peak of -0.3 dBFS does not show that the reconstructed waveform stays below 0 dBTP.

Derived MScope metrics, not standard requirements:

- PLR is the global true peak in dBTP minus integrated loudness.
- PSR is the minimum, over each 3 s window, of that window's true peak minus that window's short-term loudness. A smaller number is less headroom.
- Loudness crest is maximum momentary minus integrated.
- The fraction of 3 s short-term windows, hopped every 100 ms, at or above -20 and -16 LUFS. Overlapping windows are counted separately. This is not a unique-sample duty cycle.
- Histograms of M and S in 1 LU bins.

JSON uses null. The screen shows -inf. Values are not rounded inside the meter. The -150 dB floor still turns a tiny display level into null. Gating compares mean square, not floored decibels. Silence does not produce NaN.

## Channels

- One channel is mono, weight 1.0. The duplicated right channel that the stereo engine creates for a mono file is not measured, because that would read about +3 dB.
- Two channels are left and right, weight 1.0 each.
- Six channels are read as SMPTE order: L R C LFE Ls Rs. The order is an assumption and is labeled as one.
- Any other count uses weight 1.0 on every channel, layout `unspecified`, and a warning that an LFE may be included.

The combined MScope file report still folds more than two channels down to the first two before the rest of the analysis. `mscope loudness file` measures the file's own channel count.

## K-weighting and true peak

48 kHz uses the biquad tables published in BS.1770-5. Other rates use a bilinear shelf and highpass with the same analog constants. A quiet input with a quiet filter state is flushed, so a silent live input does not sit in denormals.

True peak at 44.1 kHz and 48 kHz uses the Annex 2 48-tap 4-phase FIR. 44.1 kHz at 4x lands at 176.4 kHz, which is a little under the 192 kHz preference. The EBU true-peak tests are specified at 48 kHz. 88.2 kHz, 96 kHz, and 176.4 kHz use a 24-tap Hann-windowed sinc at 2x, with each phase normalized to sum to 1. That is not the published 48 kHz coefficient table. 192 kHz and above use the sample peak, because no oversampling is required. The sample peak is not called a true peak at lower rates.

The existing `--true-peak` flag still feeds the older resample estimate into `dynamics.true_peak_dbtp`. It stays off unless requested, so the analysis hash does not change. The BS.1770 true peak lives on the `loudness` object and is on by default. `--no-loudness-true-peak` on file, batch, and live, and `--no-true-peak` on `mscope loudness`, turn that measurement off and record the choice.

## Live meter

The main screen adds one line when loudness is enabled: momentary, short-term, and integrated loudness, the LU reading against the meter reference, LRA, sample peak, true peak, PLR, the delta against the alignment, and the status.

`O` opens an extra page with the alignment, the meter reference, the display range, excursion counts, a bar, and a short history. `L` clears integrated loudness, maximum M, maximum S, LRA, peaks, excursion counts, and the session history. Capture keeps running. `R` still clears only the programme memory. `P` cycles ITU, EBU, ATSC, and NAB and adopts that profile's defaults, unless the alignment was set explicitly at startup. An explicit alignment stays, and the standards criterion stays off. `9` toggles the EBU +9 and EBU +18 display ranges. None of those keys restarts the BS.1770 filters except `L`.

When that same 3 s window is silent, the live loudness numbers clear with the rest of the screen: momentary, short-term, integrated, LRA, peaks, and the delta show -inf. Two seconds of digital silence arms a track boundary. The next live block starts a new loudness measurement, so the previous programme's integrated loudness, LRA, and peaks do not return and the new audio is measured from the beginning. A pause shorter than that keeps the session, and those numbers come back when the window is audible again. The same boundary restarts the other live measurements, including levels, peaks, correlation windows, and the rolling meters. The session clock keeps running. `L` still clears the loudness measurement immediately. A file stays one programme across its own gaps.

## File and batch

```text
mscope loudness file "song.flac" --profile ebu --json result.json
mscope loudness batch "D:\Music\Test Set" --profile itu --workers auto --jsonl loudness.jsonl --csv loudness.csv
```

The default profile is `itu`. Pass `--profile ebu` or `--profile atsc` when that is the question being asked. `--json -` writes the record to stdout and the text to stderr.

Batch is recursive unless `--no-recursive` is set. `--workers auto` uses up to four processes. Failures are records. The journal is `loudness.status.jsonl`, so it does not collide with `mscope.status.jsonl`. A finished file is skipped when the size, modification time, implementation id, and true-peak choice still match. Changing the profile reuses the raw measurement and interprets it again. It does not decode the file again.

The implementation id is `mscope-bs1770-1`. A later id is a new measurement generation. Keep the previous JSONL. This build does not overwrite historical numbers in place when the algorithm changes.

An ordinary `mscope file` or `mscope batch` report includes the same `loudness` object when K-weighted loudness is enabled. That block is not part of the configuration hash, so an older report is still reused by the spectral batch.

## What was checked

Synthetic equivalents of EBU Tech 3341 cases 1 through 6, 9, 12, 13, and 15 through 19 are in the test suite, plus the one-channel 997 Hz case at 0 dBFS peak. The sine cases use ±0.1 LU. The true-peak cases use +0.2 / -0.4 dB around the expected dBTP. Cases 7 and 8 need the official programme recordings and were not run. Cases 20 through 23, the single-period downsampled offsets, were not synthesized. `tools/loudness_reference.py` tells you how to point a local copy of the EBU loudness test set at this meter.

## What this is not

This meter is an implementation of the published arithmetic. It has not been certified. It does not claim compliance because a programme lands near -23 LUFS or -24 LKFS.
