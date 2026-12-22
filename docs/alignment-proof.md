# VPT visual/action alignment check

## 1. Scope and execution

One fixed analysis pass was completed for:

- Original sample: `data/raw/vpt/sample.mp4` + `sample.jsonl`
- VPT contractor episode `000000`
- VPT contractor episode `000001`

All four synthetic/unit tests passed:

```text
4 passed in 0.18s
```

The three-clip analysis completed successfully.

## 2. Methods and fixed settings

Two image-shift estimators were compared:

1. Farneback dense optical flow: median horizontal component.
2. `cv2.phaseCorrelate`: horizontal translation between consecutive grayscale ROIs.

Both use the central ROI:
- x: 10%-90% of image width
- y: 15%-82% of image height

This excludes top and bottom HUD bands but does not guarantee removal of all HUD elements.

Fixed Farneback settings:
- downscale: 0.5
- pyramid scale: 0.5
- levels: 3
- window size: 15
- iterations: 3
- polynomial neighborhood: 5
- polynomial sigma: 1.2
- flags: 0

## 3. Pairing, actions, and filtering

Transition `i` is:

`(frame[i], action[i], frame[i+1])`

For lag `L`, action `i` is compared with image transition `i + L`.
The lag sweep is fixed at `L = -5, ..., +5`.

Action signals:
- Original JSONL sample: `mouse.dx * 0.15`
- Parquet episodes: action dimension 1

GUI filtering:
- JSONL: `isGuiOpen OR isGuiInventory`
- Parquet: `observation.state[5] > 0.5`

Strong-turn threshold:
- Original threshold: 51.1 raw mouse units
- Scaled threshold: `51.1 * 0.15 = 7.665`
- Selection condition: absolute action strictly greater than 7.665
- No per-clip threshold tuning was performed.

Pearson correlation uses the selected GUI-closed strong-turn pairs.
Same-sign percentage excludes pairs where either value is exactly zero.
The count in parentheses is the number of nonzero pairs used for that percentage.

## 4. Sign convention

Positive image shift means visible scene content moved right in image coordinates.

- Farneback measures feature movement from previous frame to current frame.
- Phase correlation reports the translation from the previous ROI to the current ROI.
- A rightward camera rotation normally causes the visible scene to move left.

The reported correlations are between the action signal and image shift.
A negative correlation therefore indicates an inverse relationship.

## 5. Results: original sample

| Lag | Farneback r | Same-sign % (n) | Phase r | Same-sign % (n) | Selected steps |
|---:|---:|---:|---:|---:|---:|
| -5 | -0.1633 | 43.5294 (255) | -0.0657 | 41.5686 (255) | 255 |
| -4 | -0.2114 | 43.5294 (255) | -0.0979 | 43.9216 (255) | 255 |
| -3 | -0.2879 | 40.3922 (255) | -0.1875 | 40.0000 (255) | 255 |
| -2 | -0.3822 | 30.9804 (255) | -0.2956 | 36.0784 (255) | 255 |
| -1 | -0.2879 | 27.8431 (255) | -0.3740 | 34.5098 (255) | 255 |
| 0 | -0.2833 | 31.3725 (255) | -0.4286 | 33.7255 (255) | 255 |
| 1 | -0.2503 | 30.9804 (255) | -0.3765 | 33.7255 (255) | 255 |
| 2 | -0.2709 | 35.6863 (255) | -0.3285 | 37.6471 (255) | 255 |
| 3 | -0.2688 | 36.0784 (255) | -0.3382 | 43.1373 (255) | 255 |
| 4 | -0.2558 | 38.8235 (255) | -0.2923 | 43.5294 (255) | 255 |
| 5 | -0.1868 | 42.3529 (255) | -0.2498 | 46.2745 (255) | 255 |

Peak absolute correlation:
- Farneback: lag -2
- Phase correlation: lag 0

## 6. Results: episode 000000

| Lag | Farneback r | Same-sign % (n) | Phase r | Same-sign % (n) | Selected steps |
|---:|---:|---:|---:|---:|---:|
| -5 | -0.0564 | 49.6951 (328) | -0.0210 | 52.2796 (329) | 329 |
| -4 | -0.0598 | 51.2195 (328) | -0.0259 | 48.0243 (329) | 329 |
| -3 | -0.0871 | 46.5046 (329) | -0.0822 | 47.4164 (329) | 329 |
| -2 | -0.1825 | 35.5623 (329) | -0.1170 | 43.7690 (329) | 329 |
| -1 | -0.2018 | 32.4242 (330) | -0.1679 | 43.9394 (330) | 330 |
| 0 | -0.0816 | 37.5758 (330) | -0.1377 | 46.3636 (330) | 330 |
| 1 | -0.1896 | 31.6109 (329) | -0.0685 | 45.7576 (330) | 330 |
| 2 | -0.2116 | 37.2727 (330) | -0.0718 | 46.3636 (330) | 330 |
| 3 | -0.2106 | 40.3030 (330) | -0.0978 | 45.4545 (330) | 330 |
| 4 | -0.1187 | 48.6322 (329) | -0.0473 | 51.6717 (329) | 329 |
| 5 | -0.1034 | 46.9512 (328) | -0.0359 | 53.3537 (328) | 328 |

Peak absolute correlation:
- Farneback: lag +2
- Phase correlation: lag -1

## 7. Results: episode 000001

| Lag | Farneback r | Same-sign % (n) | Phase r | Same-sign % (n) | Selected steps |
|---:|---:|---:|---:|---:|---:|
| -5 | -0.0460 | 45.8967 (329) | 0.0239 | 54.4643 (336) | 336 |
| -4 | -0.0893 | 43.4650 (329) | -0.0360 | 53.8690 (336) | 336 |
| -3 | -0.1561 | 41.2121 (330) | -0.0994 | 51.1905 (336) | 336 |
| -2 | -0.2037 | 35.3474 (331) | -0.1256 | 46.4286 (336) | 336 |
| -1 | -0.2271 | 30.0000 (330) | -0.2623 | 41.0714 (336) | 336 |
| 0 | -0.2455 | 27.5449 (334) | -0.2188 | 44.3452 (336) | 336 |
| 1 | -0.2463 | 28.5285 (333) | -0.2791 | 40.4762 (336) | 336 |
| 2 | -0.2047 | 31.8318 (333) | -0.2106 | 41.3690 (336) | 336 |
| 3 | -0.1250 | 37.1257 (334) | -0.1046 | 43.1548 (336) | 336 |
| 4 | -0.0296 | 42.6426 (333) | -0.0595 | 44.6429 (336) | 336 |
| 5 | 0.0023 | 44.3114 (334) | -0.0374 | 45.2381 (336) | 336 |

Peak absolute correlation:
- Farneback: lag +1
- Phase correlation: lag +1

## 8. Peak-lag comparison

| Clip | Farneback peak lag | Phase peak lag |
|---|---:|---:|
| Original sample | -2 | 0 |
| Episode 000000 | +2 | -1 |
| Episode 000001 | +1 | +1 |

Neither method has the same peak lag across all three clips.

## 9. Interpretation and verdict

The measurements show predominantly negative action/image-shift correlations,
which are physically compatible with camera rotation causing the visible
scene to move in the opposite direction.

However:
- Correlation magnitudes are weak to moderate and vary by clip and method.
- Peak lags disagree across clips.
- Lag-zero same-sign percentages are below 50% in all three clips.
- The two image estimators do not produce a consistent peak-lag result.

**Verdict: visual/action temporal alignment is not validated by this check.**
This is an inconclusive/failed validation result, not evidence that the
dataset is unusable. Do not tune the threshold, ROI, or lag range to force
a pass. Further investigation would require a separately scoped experiment.

## 10. Unverified assumptions and limitations

1. Parquet metadata labels action dimensions generically as
   `action_0` through `action_21`. Dimension 1 is treated as yaw based on
   prior empirical correlation with yaw change; its semantic name is not
   explicitly declared in the metadata.
2. The state GUI field is used as supplied. The state validity mask is not
   used to independently verify every GUI-state value.
3. The central ROI reduces HUD influence but cannot remove all overlays,
   particles, animated entities, or moving objects.
4. Optical flow and phase correlation measure apparent image translation.
   Depth, camera rotation, motion blur, and scene dynamics can affect them.
5. Correlation and sign agreement are diagnostics, not causal proof.
6. The original sample and Parquet episodes use different source formats
   and action representations; the sample scaling is based on the existing
   `0.15` mouse-to-yaw conversion.

No parameter tuning or repeated analysis pass was performed.
