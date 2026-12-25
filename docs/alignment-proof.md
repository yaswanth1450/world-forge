# VPT Visual/Action Alignment Diagnostic

## Protocol

- CPU-only diagnostic; no GPU, training, or VAE execution.
- Six episodes: two validation and four train episodes from distinct groups.
- Transition `i`: `(frame[i], action[i], frame[i+1])`.
- Yaw signal: Parquet action dimension 1 (empirically identified; metadata is generic).
- GUI-open filter: `observation.state[5] > 0.5`; GUI-open actions excluded.
- Lag definition: action `i` compared with image transition `i + L`, `L = -6 ... +6`.
- Pearson uses all eligible GUI-closed pairs; sign percentage excludes exact-zero pairs.
- Image estimators: Farneback median horizontal flow and phase correlation.
- ROI: x=10%-90%, y=10%-82%; bottom HUD excluded.
- Positive image shift means scene content moves right in image coordinates.
- No action threshold, lag tuning, or threshold-based pass/fail.

Full 156-row measurement export: [`alignment-lag-sweep.csv`](alignment-lag-sweep.csv).

## Episode selection and frame alignment

| Split | Composite episode ID | Action rows | GUI-open rows | Decoded transitions |
|---|---|---:|---:|---:|
| Validation | `10xx__chunk-000__episode_000000` | 5793 | 176 | 5792 |
| Validation | `8xx__chunk-000__episode_000399` | 5152 | 867 | 5151 |
| Train | `10xx__chunk-000__episode_000001` | 5923 | 636 | 5922 |
| Train | `6xx__chunk-000__episode_000000` | 953 | 277 | 952 |
| Train | `7xx__chunk-000__episode_000000` | 5687 | 1495 | 5686 |
| Train | `9xx__chunk-000__episode_000000` | 5746 | 686 | 5745 |

Every video decoded to exactly one fewer transition than its Parquet action rows. The final action row has no following frame and is excluded from valid transition pairing.

## Peak summary

Peak is the lag with maximum absolute Pearson correlation. The adjacent-lag margin is `|r_peak| - max(|r_left|, |r_right|)`; larger positive values indicate a more distinct peak. It is descriptive, not a significance test.

| Episode | Method | Peak lag | r at peak | Same-sign % | Nonzero pairs | Adjacent-lag margin |
|---|---|---:|---:|---:|---:|---:|
| `10xx__chunk-000__episode_000000` | farneback | +1 | -0.2227 | 25.3607 | 1802 | 0.0088 |
| `10xx__chunk-000__episode_000000` | phase | +0 | -0.1379 | 35.7936 | 1802 | 0.0001 |
| `8xx__chunk-000__episode_000399` | farneback | +1 | -0.1471 | 24.9135 | 2890 | 0.0004 |
| `8xx__chunk-000__episode_000399` | phase | +0 | -0.1835 | 36.7474 | 2890 | 0.0197 |
| `10xx__chunk-000__episode_000001` | farneback | +0 | -0.2564 | 21.5612 | 2908 | 0.0081 |
| `10xx__chunk-000__episode_000001` | phase | +1 | -0.2237 | 37.9464 | 2912 | 0.0083 |
| `6xx__chunk-000__episode_000000` | farneback | -1 | -0.3919 | 22.9508 | 305 | 0.0038 |
| `6xx__chunk-000__episode_000000` | phase | +0 | -0.7146 | 12.1311 | 305 | 0.1070 |
| `7xx__chunk-000__episode_000000` | farneback | +0 | -0.3654 | 24.7495 | 2695 | 0.0549 |
| `7xx__chunk-000__episode_000000` | phase | +0 | -0.3129 | 32.2078 | 2695 | 0.0630 |
| `9xx__chunk-000__episode_000000` | farneback | +0 | -0.3946 | 15.8373 | 2974 | 0.0376 |
| `9xx__chunk-000__episode_000000` | phase | +1 | 0.0417 | 27.4807 | 2973 | 0.0136 |

Farneback peak lags: +1, +1, +0, -1, +0, +0. Same lag across all six episodes: no.

Phase peak lags: +0, +0, +1, +0, +0, +1. Same lag across all six episodes: no.

## Sign convention and interpretation

At lag zero, Farneback has a negative Pearson correlation in all six episodes. Phase correlation is negative in five episodes; the 9xx episode is a small positive exception (`r=0.0281`). Same-sign percentages at lag zero are below 50% for both methods in every episode. This predominantly inverse relationship is consistent with the physical sign convention: **a rightward camera turn moves visible scene content left**. The small 9xx phase result is weak and should not be treated as evidence of a reversed convention.

The peak-lag criterion is not fully satisfied: Farneback peak lags are `+1, +1, 0, -1, 0, 0`; phase peak lags are `0, 0, +1, 0, 0, +1`. Thus neither estimator has one common peak lag across all six episodes. Peak distinctness also varies: several peaks have small margins over a neighbouring lag, so their exact lag should not be overinterpreted.

**Conclusion:** the sign convention is predominantly consistent with rightward camera rotation producing leftward scene motion, but temporal alignment is not uniformly established across episodes. Peak-lag agreement is incomplete, and some peaks are shallow. Treat the action/visual timing as approximate rather than validated to one fixed lag. This is an empirical diagnostic, not causal proof.

## Limitations

- Action dimension 1 is treated as yaw based on prior empirical confirmation; the Parquet metadata does not provide a semantic name.
- The central ROI reduces HUD influence but cannot eliminate all overlays, particles, entities, or scene motion.
- Optical flow and phase correlation measure apparent image translation and can be affected by depth, camera rotation, motion blur, and moving objects.
- Correlation and sign percentages do not isolate camera motion causally.
- No video analysis was rerun to produce this report; the CSV records the previously captured diagnostic output.
