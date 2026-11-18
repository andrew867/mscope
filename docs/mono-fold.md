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

## What is left out

A band is eligible when its low edge is above 0 Hz, its attenuation is finite, its stereo energy is positive, and that energy is within 60 dB of the strongest band in the measurement. Fewer than three eligible bands returns a null slope. The same floor keeps a nearly silent band out of a region summary, so it cannot invent a large high-frequency loss. Missing bands are omitted. They are not replaced with zero. Serialized output uses null rather than NaN.

No composite score is derived from this shape. The corpus has to show whether the shape is common, master-dependent, genre-related, era-related, accidental, or a recognizable pattern before any classification is justified.

The live screen adds one line on a wide terminal, for example `FOLD HF-Core -1.8 dB  SLOPE -0.42 dB/oct  R² .86`. The band table remains the measurement. Narrow terminals keep the line off so the table stays readable.
