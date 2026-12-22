# WorldForge: Latent Dataset Handoff Specification

## 1. Purpose

This document defines the latent-data interface produced by the WorldForge VPT pipeline. It describes implemented behavior separately from validations that remain pending.

## 2. VAE configuration

| Property | Current value |
|---|---|
| Model | Wan2.1-T2V-1.3B |
| Checkpoint | Wan-AI/Wan2.1-T2V-1.3B-Diffusers |
| Implementation | AutoencoderKLWan |
| Latent channels | 16 |
| Input resolution | 640 × 360 |
| Latent resolution | 80 × 45 |
| Spatial compression | 8× |
| Input frame rate | approximately 20 FPS |
| Latent representation | Raw Gaussian mean |
| Input normalization | pixel / 127.5 - 1.0 |

Each saved latent file has shape `[16, 1, 45, 80]`. The encoder saves the Gaussian mean from the quantization convolution without Wan per-channel latent normalization.

## 3. Temporal convention

The VAE processes one initial source frame individually, followed by groups of four:

- latent 0: source frame 0;
- latent 1: source frames 1–4;
- latent 2: source frames 5–8;
- following latents: subsequent groups of four.

An incomplete final group is padded by repeating the last real frame. Metadata stores source frames, processed frames, and padding count.

## 4. Action/latent transition convention

The implemented convention is `frame[i] + action[i] -> frame[i+1]`. The final Parquet action row is excluded because it has no following source frame.

Camera pitch/yaw deltas are summed per temporal group. Binary control dimensions are averaged to represent activation fraction. The latent sequence loader returns:

| Tensor | Shape (batch=2, history=4) | Meaning |
|---|---|---|
| `history_latents` | `[2, 4, 16, 45, 80]` | Previous four latent frames |
| `history_actions` | `[2, 3, 22]` | Actions between history latents |
| `target_latent` | `[2, 16, 45, 80]` | Next latent target |
| `target_action` | `[2, 22]` | Action associated with target transition |

These are the loader's expected contract; validate them with the real-data DataLoader before model integration.

## 5. Episode split

The selected manifest contains 22 composite IDs. Split generation uses seed 18 and counts 18 train, 2 validation, and 2 test. Existing encoded episodes are kept in known splits:

- `10xx__chunk-000__episode_000001`: train
- `10xx__chunk-000__episode_000000`: validation

Every episode must occur in exactly one split. The test split is excluded from training and validation.

## 6. Measured benchmark

One episode on an RTX 4050 (6,141 MiB total) encoded 1,134 source frames into 285 latent frames in 170.65 seconds. Output size was 31.35 MiB; peak PyTorch allocated memory was 2,138.52 MiB and peak reserved memory was 2,614 MiB. This one-episode measurement is not a guarantee of identical speed or memory on all videos.

Raw data, Parquet files, and latent arrays remain local and Git-ignored. The per-episode 22-row status report must be generated after the local batch completes.

## 7. Known limitations

- Optical-flow/action correlation checks showed weak-to-moderate correlations with inconsistent peak lags. The visual/action alignment report concluded alignment was not validated by that experiment.
- Unit tests validate action aggregation and sequence shapes, not causal camera controllability.
- A/D strafing and mouse-yaw camera rotation are separate action dimensions.
- Pickup and obstacle-avoidance actions are not established as reliably labelled tasks.
- VAE reconstruction does not establish action-conditioned prediction.
- Long-horizon autoregressive consistency has not been evaluated.

## 8. Handoff checks

Before real DiT training:

1. Verify every selected latent directory and metadata record.
2. Load train and validation splits separately.
3. Build a DataLoader batch and verify shapes, dtypes, and finite values.
4. Confirm action semantics against source Parquet rows.
5. Keep test episodes untouched until final evaluation.

No claim of successful real-data DiT training, DDIM sampling, 30+ frame consistency, or interactive generation is made.
