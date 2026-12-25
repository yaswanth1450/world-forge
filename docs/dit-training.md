# Action-Conditioned DiT Training

This document describes the current training pipeline for the
`ActionConditionedDiT` model.

The trainer implements epsilon prediction. It samples diffusion timesteps,
adds Gaussian noise to the target latent using a linear variance-preserving
beta schedule, and minimizes mean squared error (MSE) between predicted and
actual noise.

The model receives:
- Historical latent frames.
- Historical action vectors.
- The action associated with the target transition.
- A noisy target latent.
- A sampled diffusion timestep.

The model predicts the noise added to the target latent.

## Dataset selection and split integrity

The trainer reads the episode-level manifest and `splits.json`. It does not
reassign episodes and does not use test episodes for training or validation.

The selected dataset contains 22 composite episode IDs:

| Split | Episodes |
|---|---:|
| Train | 18 |
| Validation | 2 |
| Test | 2 |

All 22 selected episodes have encoded latent data and resolve through the
latent index. The training dataset contains 17,267 sequence samples, and the
validation dataset contains 2,432 sequence samples in the inspected local
dataset state.

The training and validation datasets are constructed from their assigned
splits. Test episodes are not loaded into the training or validation loop.

## Latent normalization

The VAE encoder stores raw Gaussian-mean latents. The saved latent arrays are
not modified by the normalization step.

The script `scripts/compute_latent_stats.py` computes per-channel statistics
using only the 18 training episodes. It uses population variance
(`ddof=0`) over the latent spatial values and accumulates statistics in
float64.

The resulting statistics are stored locally at:

```text
data/processed/vpt/latent_stats.json
```

This generated statistics file is not intended for Git.

The training code loads the statistics and verifies that:
- The statistics identify the train split.
- The recorded training episode IDs match the current training split.
- The latent channel count matches the model input.

The `LatentNormalizer` standardizes latent tensors along the channel dimension.
It supports batched `[B, C, H, W]` tensors and temporal
`[B, T, C, H, W]` tensors.

Normalization is applied on the fly to historical and target latents in both
training and validation. The original saved latent arrays remain unchanged.
A channel with zero standard deviation uses a replacement standard deviation
of 1 to avoid division by zero.

The normalizer state is stored in the best checkpoint under
`latent_normalizer`. Future inference code must restore these exact statistics
from the checkpoint and use the corresponding inverse transformation when
decoding generated latents. It must not fit new statistics on validation,
test, or inference data.

Compute or refresh the statistics with:

```bash
PYTHONPATH=src python scripts/compute_latent_stats.py
```

## Action normalization

The trainer fits an `ActionNormalizer` using valid aggregated action
transitions from the training dataset only.

It standardizes the two mouse delta dimensions (indices 0 and 1) using the
training mean and population standard deviation. Keyboard/action dimensions
(indices 2 onward) are left unchanged.

The same fitted statistics are applied to historical and target actions in
both training and validation. Validation and test data are not used to fit
the normalizer. If a mouse dimension has zero variance in the training data,
its standard deviation is replaced with 1 to avoid division by zero.

The selected action normalizer statistics are stored in `best.pt` under
`action_normalizer`. Future inference code must restore these exact statistics
from the checkpoint and apply them to incoming actions; it must not fit a new
normalizer on inference data.

## Historical-latent noise augmentation

The trainer supports optional Gaussian noise augmentation on historical latent
inputs.

- Default standard deviation: `0.01`.
- Applied only during training.
- Applied after latent normalization.
- Applied only to historical latent frames.
- Target latents are not augmented.
- Validation inputs are not augmented.
- Set the standard deviation to `0` to disable augmentation.

The CLI option is:

```text
--history-noise-std
```

For example, to disable augmentation:

```bash
PYTHONPATH=src python scripts/train_dit.py \
  --epochs 5 \
  --batch-size 1 \
  --history-noise-std 0
```

The setting is stored in the best checkpoint under `history_noise_std` and
included in the training summary.

## Small-subset overfit diagnostic

The script `scripts/overfit_dit.py` is a bounded diagnostic. It uses 64 fixed
training samples and the existing default `ActionConditionedDiT` architecture.
It does not modify the main training hyperparameters and does not save a
training checkpoint.

The completed diagnostic used:
- Device: NVIDIA GeForce RTX 4050 Laptop GPU.
- Fixed samples: 64.
- Batch size: 1.
- Learning rate: `1e-4`.
- Diffusion noise steps: 1000.
- Optimization steps: 200.

Observed summary:

| Measurement | Result |
|---|---:|
| First 10-step mean loss | 1.287458 |
| Last 10-step mean loss | 0.997122 |
| Final step loss | 1.009634 |
| Minimum step loss | 0.982272 |
| Completed steps | 200 |

The diagnostic passed its bounded criterion: the last 10-step mean was below
1.0 and lower than the first 10-step mean.

This result only indicates that the model can reduce the objective on a small
fixed subset. It does not demonstrate that generated frames are realistic,
that camera actions are followed correctly, or that objects remain consistent
during a long autoregressive rollout.

Run the diagnostic with:

```bash
PYTHONPATH=src python scripts/overfit_dit.py
```

## Training

From the repository root with the project environment activated, the following
five-epoch baseline was run on an NVIDIA GeForce RTX 4050 Laptop GPU with
approximately 6 GiB VRAM:

```bash
PYTHONPATH=src PYTHONUNBUFFERED=1 python scripts/train_dit.py \
  --epochs 5 \
  --batch-size 2 \
  --workers 0 \
  --output-dir outputs/dit-a5-training
```

The run processed the full training and validation datasets each epoch:
17,267 training sequence samples and 2,432 validation sequence samples.
Observed results:

| Epoch | Training loss | Validation loss |
|---:|---:|---:|
| 1 | 0.749031 | 0.719835 |
| 2 | 0.717175 | 0.715649 |
| 3 | 0.712156 | 0.711110 |
| 4 | 0.711348 | 0.706622 |
| 5 | 0.708946 | 0.706487 |

The best validation loss was **0.706487** at epoch 5. The checkpoint was saved
to `outputs/dit-a5-training/best.pt`; the epoch history was saved to
`outputs/dit-a5-training/history.json`. Both are local artifacts and must not
be committed.

This is evidence that the training pipeline completed on the selected real-data
splits and that the recorded losses decreased over these five epochs. It is not
evidence of generated-frame quality, correct left/right camera movement, or
30+ frame object consistency. The five-epoch run is a baseline, not a claim of
converged or production-ready world generation.

A separate bounded benchmark also completed for one epoch with batch size 2
and 50 training batches (training loss 1.192627, validation loss 1.062670).
A one-epoch batch-size-1 smoke test completed with training loss 1.325816 and
validation loss 1.307490. These are pipeline checks with different training
budgets and should not be compared as controlled convergence experiments.

For a bounded one-epoch smoke run:

```bash
PYTHONPATH=src python scripts/train_dit.py \
  --epochs 1 \
  --batch-size 1 \
  --max-train-batches 1
```

The compact default DiT is intended as an initial baseline for constrained
GPUs. The inspected development GPU is an NVIDIA RTX 4050 Laptop GPU with
approximately 6 GiB of VRAM. Monitor memory use and runtime before attempting
long training runs.

Outputs are written under the directory supplied with `--output-dir`.
The default is:

```text
outputs/dit/best.pt
outputs/dit/history.json
```

The verified five-epoch baseline used:

```text
outputs/dit-a5-training/best.pt
outputs/dit-a5-training/history.json
```

Checkpoints and training outputs must not be committed.

The best checkpoint contains the model weights, model configuration,
action-normalizer state, latent-normalizer state, history-noise setting,
epoch, train loss, validation loss, and seed.

## Training metrics

The current training objective is continuous diffusion-noise prediction.
The primary recorded metrics are:
- Training epsilon-prediction MSE loss.
- Validation epsilon-prediction MSE loss.
- Best validation loss used for checkpoint selection.

The training history is written to `history.json` inside the selected output
directory (default: `outputs/dit/history.json`). The five-epoch baseline
history is at `outputs/dit-a5-training/history.json`.

Validation loss is stochastic because fresh diffusion noise and timesteps are
sampled during evaluation. Small epoch-to-epoch changes should therefore not
be treated as definitive improvements. A deterministic validation procedure
may be useful in a later evaluation iteration.

Accuracy, precision, recall, and F1 are classification metrics. They are not
directly applicable to the current continuous noise-prediction objective.
They could be used by a separate action-recognition evaluator if one is
implemented later.

## Generated-output evaluation: planned, not yet implemented

The following metrics require a working sampler and generated outputs paired
or compared with suitable reference data:

- PSNR: pixel-level reconstruction similarity for paired frames.
- SSIM: structural similarity for paired frames.
- LPIPS: learned perceptual similarity for paired frames.
- FVD: distribution-level comparison of generated and reference video clips.

Additional future evaluation should cover:
- Temporal consistency across autoregressive frames.
- Action adherence, including whether left and right actions produce the
  expected camera movement.
- Object consistency over 30 or more generated frames.
- Generation FPS.
- Per-frame generation latency.
- GPU memory use.

These metrics are not currently reported by the training pipeline. No
generated-output scores should be reported until the sampler, evaluation
inputs, and metric implementation are available.

## Limitations and next milestones

- A five-epoch real-data DiT baseline has completed, but it is not a
  convergence or generation-quality claim.
- The small-subset overfit diagnostic is not a generation-quality evaluation.
- DDIM sampling is not implemented.
- Autoregressive rollout is not implemented.
- Consistency distillation is not implemented.
- Generated-frame/video metrics are not implemented.
- Left/right camera controllability has not been established.
- 30+ frame object consistency has not been established.
- React/WebRTC interactive generation is not implemented.

The next milestone is to implement and test a sampler that restores the
checkpoint's model, action-normalizer, and latent-normalizer states. Then
evaluate generated frames for left/right action adherence and temporal
consistency. The current training baseline alone does not satisfy those
mid-review generation tests.
