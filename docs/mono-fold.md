# Mono fold-down shape

Older stereo programme can keep its musical core in the mono sum while more of the high-frequency energy sits in the Side channel. A mono fold then loses more energy as frequency rises. That is a hypothesis worth measuring. It is not, by itself, evidence of a production technique.

MScope already measures, in every band:

- `MONO Δ`, which is `mono_energy_delta_db = 10 log10(E_M / stereo_energy)`
- Mid percent and Side percent
- correlation
- the existing mono-retention fraction

Those measurements stay as they are. The fold description is built from them, and the raw band rows are kept.

## Per-band attenuation

For each existing detail band the stored `mono_delta_db` is the unrounded `mono_energy_delta_db`. A file report normally takes that from the time-domain Butterworth measurement. If those levels are absent, the same ratio is taken from the spectral Mid and Side energies and `mono_delta_source` says `spectral_fallback`. There is not a second definition.

## Slope

For each eligible band, `x` is `log2` of the geometric center and `y` is the fold-down attenuation in dB. The line is ordinary least squares:

```text
mono_delta_db = intercept + slope * log2(frequency_hz)
```

`mono_fold_slope_db_per_oct` is that slope for bands whose low edge is at least 250 Hz. About 0 dB/octave means little frequency dependence. A negative slope means more high-frequency loss in the mono sum. A positive slope means more low-frequency attenuation. `mono_fold_slope_full_db_per_oct` is the same fit with the lower bands included. Both are stored. `mono_fold_slope_core_hf_db_per_oct` is the same number as the unsuffixed slope.

This is a descriptive regression. It is not an equalizer measurement.

## Regions

Region values sum energy and convert once. They are not an average of the decibel readings. One band at 0 dB and another at -10 dB, with equal energy, combine to about -2.6 dB, because `10 log10((1 + 0.1) / 2)` is not -5.

- `mono_core_delta_db` combines 250–500 Hz and 500 Hz–2 kHz.
- `mono_presence_delta_db` is 2–6 kHz.
- `mono_hf_delta_db` combines 6–12 kHz and 12–20 kHz.
- `mono_hf_minus_core_db` is the high-frequency value minus the core value. A negative number means the mono sum loses more high-frequency energy than core energy.

## Low frequency stays separate

Side energy below 120 Hz can come from a transfer, a phase shift, rumble, leakage, or intentional width. It is reported on its own:

- `lf_side_percent_below_120`
- `lf_mono_delta_db`
- `lf_correlation`

The primary slope does not include that region. The 20–80 Hz attenuation is also kept as `lf_sub_mono_delta_db`.

## Side gradient

`side_gradient_pct_per_oct` fits Side percent against `log2` of frequency from 250 Hz upward. It is calculated from the Side percentages. It is not derived from the mono-delta slope. A rising Side contribution and a mono loss with some other cause are different descriptions.

## Retention

`mono_retention_above_6k_pct` is the existing 6–20 kHz `mono_retention_percent`. `mono_retention_core_pct` is the same fraction on the summed 250 Hz–2 kHz spectral energies.

```text
100 * spectral E_M / (spectral E_M + spectral E_S)
```

The denominator is spectral Mid plus Side energy. It is not loudness and it is not RMS amplitude. It is also not `MONO Δ`.

## PAHF

PAHF is a derived research descriptor, formula version 1:

```text
PAHF = max(0, -ΔHF-Core) × R²
```

`ΔHF-Core` is `mono_hf_minus_core_db`, the mono high-frequency attenuation minus the mono musical-core attenuation, in dB. `R²` is `mono_fold_slope_r2`, the coefficient of determination from the existing 250 Hz to 20 kHz mono fold-down regression.

The loss term is the attenuation magnitude. A high-frequency region that holds up as well as the core, or better, contributes 0. `R²` is the confidence that the band-by-band loss follows a coherent frequency trend. A large raw high-frequency loss caused by one or two anomalous bands should not receive the same PAHF as a smooth, systematic frequency-dependent loss.

PAHF does not use the slope magnitude. Two recordings can share a PAHF and still have different fold-down shapes, so `mono_fold_slope_db_per_oct` stays in the result.

This is not a standardized metric. It is not a psychoacoustic quality score, a mono compatibility score, an AM compatibility score, a mastering quality score, a compliance metric, or a 0 to 100 index. It is not evidence of an intentional production technique.

A large PAHF means both of these:

1. the 6 to 20 kHz region loses substantially more energy in mono than the musical core, and
2. the band-by-band fold-down loss follows a reasonably coherent frequency trend.

A small PAHF may mean little high-frequency loss, irregular or non-monotonic loss, a poor regression fit, or some combination of those. The raw measurements stay because PAHF compresses them.

`pahf` is null when `mono_hf_minus_core_db` is unavailable, when `mono_fold_slope_r2` is unavailable, or when fewer than three eligible bands were available. Missing data is not replaced with zero. A valid HF-Core of zero or above is `pahf = 0`. PAHF is never negative. An R² that sits a tiny amount outside 0..1 because of floating-point noise is clipped to that range for the product only. An R² that is genuinely outside 0..1 leaves `pahf` null and leaves the stored R² unchanged.

Worked examples of the formula, not measurements of particular recordings:

```text
HF-Core  -2.88 dB
Slope    -0.73 dB/oct
R²        0.85
PAHF     2.45
```

```text
HF-Core  ~0.00 dB
Slope    +0.02 dB/oct
R²        0.04
PAHF      0.00
```

The first is `2.88 × 0.85`. The stored value keeps full precision, so JSON may show `2.448` while a human line shows `2.45`. The second has no additional high-frequency attenuation, so the product is zero even though a slope and an R² exist.

Version 1 is frozen research methodology. Do not retune the coefficients because another formula separates a music corpus more neatly. If later evidence justifies a different formula, keep version 1 under the name PAHF and add a separately named descriptor, with a written reason for the change.

PAHF v1 measures coherent preferential HF degradation relative to the musical core. It can be zero when the high-frequency region loses energy in the mono sum at about the same rate as the core, including when the whole mix loses energy together.

## PAHF v2

PAHF v2 adds absolute HF fold loss and a temporal lower-tail correction so substantial broadband or dynamically exposed HF loss does not disappear when HF-Core is near zero.

```text
A = max(0, -mono_hf_delta_db)
R = PAHF v1
T = max(0, -mono_hf_delta_window_p10_db)
D = max(0, T - A)
PAHF v2 score = A + R + D
```

`A` is the programme-integrated absolute HF loss. `mono_hf_delta_db` sums linear energy from 6 to 20 kHz and converts once. It is not the average of the 6–12 kHz and 12–20 kHz decibel readings. `mono_retention_above_6k_pct` stays beside it. The two describe the same region in different units, and neither is reconstructed from rounded display text.

`R` is the stored version-1 PAHF. It is not recomputed with adjusted R², the high-resolution R², Spearman rho, or the slope magnitude.

`T` is the lower tail of the 3.0 s / 1.0 s HF-delta windows. p10 is the more negative end. One anomalous window does not set the score. `D` is how much worse that tail is than the integrated absolute loss. Equivalently the full score is `max(A, T) + R`. The stored definition keeps `A + R + D` so the three components stay visible.

A and D are in dB. R is a dB-like penalty weighted by R². The sum is a PAHF v2 score, not a physical dB measurement. The raw HF delta remains the dB measurement. Nothing in the formula is clipped.

LRA and crest factor are not inputs to PAHF v2. They remain independent measurements used to test whether programme dynamics correlate with temporal mono-fold behavior. Stereo width, correlation, and the low-frequency score are independent as well. PAHF v2 is not a measure of artistic quality, and it is not tuned to chart position, radio longevity, genre, or era.

`pahf_v2_static` is `A + R`. It is available whenever both components are. `pahf_v2_dynamic_excess_db` and `pahf_v2_tail_loss_db` are null when no valid p10 exists. They are not stored as zero to fill that gap.

When a finished analysis has no valid 3-second HF-delta window, the full score falls back to the static score and `pahf_v2_origin` is `static_fallback`. A record that can supply A and R but has never stored the HF-delta windows keeps `pahf_v2` null and uses `derived_static`. That fallback is visible. A full score with a measured tail uses `temporal`.

The HF-delta window uses the same 3.0 s duration, 1.0 s hop, and `(n - 1) * q / 100` percentile as the version-1 window distribution. A window enters it only when `mono_hf_delta_db` is finite under the existing 60 dB eligibility rule. Silence and absent HF energy increment `mono_hf_delta_window_count`, do not increment the valid count, and do not become 0 dB. `mono_hf_delta_window_method_version` is `"1"`. `pahf_v2_version` is `"2"`. A later change to this formula increments that version. Version 1 stays `"1"`.

The live v1 line is unchanged. A wide terminal adds a second line with the session score, the static score, the dynamic excess, the current HF delta, and the integrated HF delta. The full score is labeled `PAHF2`, not `INT` or `NOW`: it includes the temporal p10 excess, so it is a session score rather than an integrated average. `INT` on that line is the integrated HF delta. The same line shows the valid HF-delta window count. Until 30 valid windows exist, about half a minute of eligible audio, that score is marked `PROVISIONAL`. The number is still the formula. A p10 from fewer windows is mostly the worst few hops, so the mark says the tail is not settled yet. `F` adds the components, the p10, and HF retention under the existing research line. A finished text report has a PAHF v2 section that shows why the score is not zero. The provisional mark is live display only. It is not stored and it does not change the score.

An existing version-1 record can gain A, R, and `pahf_v2_static` from `mono_hf_delta_db` and `pahf` without decoding. D, T, the full score, and the HF-delta percentiles require the source unless those window values are already stored. They are not filled from LRA, crest factor, or the version-1 PAHF windows. A complete version-1 corpus record stays skipped when version 2 is absent. Resume does not discard that work.

The result keeps the Side gradient beside PAHF. Mono fold slope asks whether mono attenuation becomes progressively stronger with frequency. Side gradient asks whether Side energy itself increases with frequency. PAHF uses only the mono fold-down regression.

## What is left out

A band is eligible when its low edge is above 0 Hz, its attenuation is finite, its stereo energy is positive, and that energy is within 60 dB of the strongest band in the measurement. Fewer than three eligible bands returns a null slope. The same floor keeps a nearly silent band out of a region summary, so it cannot invent a large high-frequency loss. Missing bands are omitted. They are not replaced with zero. Serialized output uses null rather than NaN.

No composite score is derived from this shape. The corpus has to show whether the shape is common, master-dependent, genre-related, era-related, accidental, or a recognizable pattern before any classification is justified.

## Programme integration

File analysis and the stored corpus value use one accumulation of linear spectral energy for the whole programme. Band Mid percent, Side percent, mono delta, and correlation are derived from those sums at the end. PAHF is then the version-1 formula on that one fold. It is not the mean or median of window PAHF values. The formula is nonlinear, so an average of window values is a different number.

The same accumulators feed a live programme value. The rolling window stays beside it and uses the same band levels as the live table, because the current section can differ from the programme. A wide live line can show both, for example `PAHF NOW 0.69  INT 0.18  HF-Core -0.85 dB  SLOPE -0.29 dB/oct  R² .81`. The HF-Core, slope, and R² on that line are the window. `INT` is the programme PAHF. A narrow terminal keeps the shorter window line. The band table stays.

`R` clears the programme score, the spectral accumulators, the integrated PAHF, and the window-statistic ring. `L` resets the loudness session only. `F` shows one extra research line under the live PAHF readout. A silent rolling window blanks the live fold lines, including PAHF and PAHF2, at the same time as the other meters. The stored programme is left in place through that gap. Two seconds of digital silence arms a track boundary, and the next audio in a live session starts a new programme: integrated fold, loudness, levels, peaks, correlation windows, and the rolling meters. The session clock keeps running. A file stays one programme across its own gaps. A short pause that ends before the boundary keeps the history. Exact digital silence adds nothing to the spectral sums. The existing 60 dB eligibility rule still drops a band that is far below the strongest band in the programme, so a quiet region cannot invent a slope.

File analysis also stores a distribution of 3.0 s windows hopped by 1.0 s, aligned to the existing 0.1 s level hop. A window whose PAHF is unavailable, including a silent window, is counted and then left out of the percentiles. It is not stored as PAHF 0. A file shorter than 3.0 s keeps its programme fold and records zero windows. These percentiles describe variation through the song. They are not the programme value, and they are not a mean of the windows.

`pahf_origin` says whether the stored value was calculated with the original analysis (`original`), filled later from compatible stored inputs (`derived`), or produced by a new spectral pass (`recomputed`). The number is the same formula either way.

## Corpus resume

`mscope batch` resumes unless `--overwrite` is set. A finished JSON file is not treated as complete by itself. The runner reads the record and classifies it:

- `SKIP` when the current measurements and their algorithm versions are already present
- `NEW` when there is no record
- `BACKFILL` when a current measurement can be added without discarding valid ones
- `REPAIR` when the record is unreadable or was produced by an incompatible configuration or formula
- `FAIL` when the source cannot be read. The existing record is left in place

`--backfill-missing` is the explicit name for that fill. `--dry-run` prints the classification and does not write. PAHF version 1 is derived from stored `mono_hf_minus_core_db`, `mono_fold_slope_r2`, and the eligible band count when those fields are present. If they are absent, stored bands can rebuild the fold only when they still carry linear energy, not from a decibel delta alone. Otherwise the source is decoded and the spectral pass is run again. An incompatible metric version is not mixed into the current formula. The replacement is written through a temporary file and replaces the original only after it validates. The folder summary is rebuilt from the records of that run, so a backfilled file is counted once.

The live screen keeps one line. On a wide terminal without a separate programme value it reads `PAHF 2.45  HF-Core -2.88 dB  SLOPE -0.73 dB/oct  R² .85`. A narrow terminal shortens that to `PAHF 2.45  HF -2.88  -.73/oct  R² .85` instead of wrapping the row. The band table remains the measurement. A finished text report groups the same values with the supporting research descriptors, HF retention, and the Side gradient. Display rounding uses two decimal places and does not print `-0.00`. The stored numbers are not rounded to match the screen.

Schema version stays `1.0`. `pahf`, `analysis_components`, and `metric_versions` are optional and are not part of the configuration hash. Older records that omit the new metadata stay valid. A missing PAHF version is treated as version 1 when the stored value matches the formula. Folder statistics include a PAHF distribution (`count`, `valid_count`, mean, median, standard deviation, p10, p25, p50, p75, p90, min, max) and no quality bins. The summary is regenerated from the canonical file records after a resume or backfill.

A record that already has PAHF version 1 can gain the broad research descriptors without decoding. Fit-band count and adjusted R² come from the stored R² and band count. HF-step comes from the stored HF and presence deltas. Spearman rho, the step counts, and the regional correlations come from the stored band rows. High-resolution bands and the window distribution are absent until a later source pass. A PAHF version 1 record that is still missing those two is a valid partial record. The runner does not restart the corpus to fill them.

## Supporting measurements

These fields sit beside PAHF version 1. They are not combined into another product. None of them is a judgment of artistic quality.

R² asks how linear the spectral trend is. Adjusted R² uses `1 - (1 - R²) * (n - 1) / (n - 2)`, where `n` is the number of bands in that same fit. It is null when the fit is unavailable or `n` is 2 or fewer. The same raw R² with a smaller `n` therefore carries a larger penalty. PAHF version 1 still multiplies by the raw R².

Spearman rho is the rank correlation of log-frequency order with mono attenuation on those same bands. Ties use average ranks. Rho is null when fewer than two bands are available, and also when every eligible attenuation is tied, because that ranking has no variation. A value near -1 means attenuation becomes more negative as frequency rises. A value near 0 means there is little consistent order. A value near +1 means attenuation improves toward high frequencies.

Downward steps count adjacent eligible bands, ordered from low to high, whose higher band is more than 0.05 dB more negative. An ineligible or missing band breaks the chain and is not compared across. `possible_steps` is the number of those neighbor pairs. Upward and flat steps use the same 0.05 dB tolerance.

HF-step is `mono_hf_delta_db - mono_presence_delta_db`. Presence is 2–6 kHz and HF is 6–20 kHz. HF-Core still compares HF with the 250 Hz–2 kHz core. HF-step describes the presence-to-HF transition. It is a diagnostic.

The high-resolution regression is derived from 19 stored 1/3-octave band measurements from 250 Hz through 16 kHz. The raw band results are retained so the regression and later analyses can be reproduced without decoding the source audio again.

PAHF v1 continues to use the original broad-band raw R². The high-resolution fit is supporting evidence and does not alter PAHF v1.

Each stored row has `center_hz`, `low_hz`, `high_hz`, `mono_delta_db`, `mid_percent`, `side_percent`, `correlation`, `mid_energy`, `side_energy`, `stereo_energy`, `eligible`, and `ineligible_reason`. The edges are `center / 2^(1/6)` and `center * 2^(1/6)`, and both edges are stored rather than reconstructed later. Rows are ordered from low frequency to high. `eligible` is the set that entered the fit. A row that did not enter it carries `non_finite` or `below_energy_threshold`. The 60 dB rule is unchanged. `high_resolution_fold_method_version` is `"1"` for this layout, this integration, and this eligibility rule. A later change to any of those increments that version. The same rows are not copied into the folder summary. That summary keeps the five `mono_fold_hr_*` scalars. A record that has PAHF version 1 and no `high_resolution_bands` stays valid. Those rows are not invented from the seven broad bands.

Window percentiles use linear interpolation at position `(n - 1) * q / 100`. `pahf_window_iqr` is p75 minus p25. `mono_hf_minus_core_window_p10_db` is the more negative end of the HF-Core window distribution. It is not labeled as a worst case. `pahf_window_count` includes invalid windows. `pahf_window_valid_count` does not. Provenance records `mono_fold_method_version`, `high_resolution_fold_method_version`, `window_duration_seconds` (3.0), and `window_hop_seconds` (1.0).

Regional correlations `mono_core_corr`, `mono_presence_corr`, and `mono_hf_corr` come from the accumulated cross-spectrum of the matching band. They explain a mechanism. A large PAHF with a negative HF correlation is consistent with cancellation. A large PAHF with a correlation near zero is consistent with decorrelated high-frequency energy. The consequence is already in HF-Core, so correlation stays out of the product.

For a later plot of SCBI against PAHF, the stronger SCBI sits to the right and the lower PAHF sits upward. That reversed PAHF axis is a display choice. It does not change the measurement.
