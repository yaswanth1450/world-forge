# Week 2 — VPT Data Scale-up Plan

## Objective

Expand the selected VPT Minecraft Contractor subset while preserving episode-level separation and reproducibility.

## Verified starting point

- Manifest contains 22 selected VPT episodes.
- Encoder uses Wan2.1-T2V-1.3B and stores raw Gaussian means.
- Latents have 16 channels and spatial dimensions 45×80.
- Source videos are 640×360 at approximately 20 FPS.
- Split seed is 18: 18 train, 2 validation, 2 test.
- Existing episode `10xx__chunk-000__episode_000001` is fixed to train.
- Existing episode `10xx__chunk-000__episode_000000` is fixed to validation.

## Measured single-episode benchmark

RTX 4050 with 6,141 MiB reported memory:

| Metric | Measurement |
|---|---:|
| Episode | `6xx__chunk-001__episode_001799` |
| Source frames | 1,134 |
| Latent frames | 285 |
| Wall time | 170.65 seconds |
| Latent files | 285 |
| Latent storage | 31.35 MiB |
| Peak PyTorch allocated | 2,138.52 MiB |
| Peak PyTorch reserved | 2,614 MiB |
| Finite-value check | Passed |

This is one measured episode. It does not guarantee identical performance for other videos. PyTorch memory statistics do not include all system GPU allocations. A rough linear estimate for the other 19 episodes was about 3 hours 41 minutes and 2.4 GiB; actual results must be measured.

## Work status

| Work item | Status |
|---|---|
| VPT inventory and manifest | Complete |
| Action conversion and temporal aggregation | Implemented; visual alignment inconclusive |
| Reproducible 18/2/2 split | Implemented, seed 18 |
| Two original latent episodes | Encoded |
| One-episode benchmark | Complete |
| Remaining 19 episode encoding | Pending local execution |
| Full per-episode latent integrity report | Pending |
| Latent sequence dataset | Implemented; full-real-data smoke test pending |
| Real DiT training and quality evaluation | Not established |
| DDIM and autoregressive rollout | Pending |
| React/WebRTC playground | Pending |

## Integrity rules

- Each composite episode ID belongs to exactly one split.
- Never divide frames from one episode across splits.
- Do not use test episodes during training or validation.
- A completed latent directory is reusable only if its metadata source path matches the manifest and all latent files pass integrity checks.
- Raw datasets, Parquet files, latents, checkpoints, reports, and temporary outputs stay outside Git.

## Next steps

1. Run the resumable batch encoder locally.
2. Review the final 22-episode status table and resolve failures.
3. Build train and validation datasets using the split file.
4. Verify DataLoader tensor shapes, dtypes, finite values, and action semantics.
5. Revisit camera/action visual alignment before claiming left/right controllability.

## Scope boundaries

Keep VPT Minecraft Contractor data as the primary dataset. Do not mix other datasets or incompatible action spaces into this pipeline. Pickup and obstacle-avoidance remain stretch goals.
