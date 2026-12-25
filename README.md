# WorldForge 🌍

### Action-Conditioned Generative World Model

WorldForge is an experimental action-conditioned generative world model. It is
designed to predict future visual observations from a sequence of previous
observations and the actions taken between them.

The primary dataset is the OpenAI VPT Minecraft Contractor dataset: first-person
gameplay video paired with keyboard and mouse annotations. The current
implementation focuses on the video-to-latent pipeline, temporal action
representation, latent sequence dataset, and an initial action-conditioned
Diffusion Transformer (DiT) training pipeline. Successful optimization on a
small diagnostic subset does not yet establish visual generation quality or
reliable action controllability.

## Architecture

```text
VPT video + action annotations
       |                 |
       v                 v
  Wan2.1 VAE        22-D action conversion
       |                 |
       v                 v
  latent frames -> temporal sequence dataset
                         |
                         v
              Action-conditioned DiT
                         |
                         v
              predicted future latent
                         |
                         v
                    VAE decoder
```

The intended interactive system will later include a few-step diffusion sampler,
autoregressive prediction, and a React/WebRTC playground. These are future
milestones and are not currently claimed as implemented.

## Implemented components

- VPT episode manifest and deterministic episode-level split tooling.
- A selected set of 22 composite episode IDs split into 18 train, 2 validation,
  and 2 test episodes.
- 22-dimensional keyboard and mouse action representation.
- Frame-to-next-frame action convention and temporal action aggregation.
- Wan2.1-T2V-1.3B streaming VAE encoder.
- Raw Gaussian-mean latent extraction and storage.
- Composite episode IDs, legacy-path compatibility, and validated latent indexing.
- Latent sequence dataset for historical latent/action context and a target latent.
- Action-conditioned DiT architecture and epsilon-prediction training loop.
- Training-only action normalization for mouse delta dimensions.
- Training-only, per-channel latent normalization computed from training episodes.
- Optional Gaussian noise augmentation on historical latent inputs during training.
- A small-subset overfit diagnostic for checking whether the DiT optimization
  pipeline can reduce its training loss.
- Unit and integration tests for normalization, data handling, and training logic.
- VAE reconstruction evaluation tooling.

## Dataset conventions

- Source videos: 640×360, approximately 20 FPS.
- Primary dataset: OpenAI VPT Minecraft Contractor data.
- VAE: `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`.
- Saved latent shape: `[16, 1, 45, 80]` per encoded latent item.
- Latent representation: raw Gaussian mean saved without modifying the source
  latent arrays.
- Temporal encoder: first frame individually, then groups of four.
- Actions: camera deltas are summed per latent transition; binary controls are
  averaged.
- Action vector: 22 dimensions, including mouse movement and keyboard controls.

See [latent dataset handoff](docs/latent-dataset-handoff.md) and
[action schema](docs/action-schema.md).

## Dataset splits and data policy

The selected manifest contains 22 composite episode IDs. The reproducible split
uses seed 18:

| Split | Episodes |
|---|---:|
| Train | 18 |
| Validation | 2 |
| Test | 2 |
| Total | 22 |

All 22 selected episodes have been encoded and resolved through the latent index:
18 train, 2 validation, and 2 test. The training pipeline uses only the train
split to compute latent and action normalization statistics. Test episodes are
not used for training or validation.

Raw videos, Parquet data, generated latents, normalization-statistics files,
checkpoints, and temporary outputs remain local and Git-ignored. Do not commit
these files.

## DiT training pipeline

The trainer uses the existing `ActionConditionedDiT` model to predict the
Gaussian noise added to a target latent. The input includes historical latent
frames, historical actions, the target action, and a noisy target latent.

Before training:
- Per-channel latent statistics are computed from the 18 training episodes.
- Mouse delta statistics are fitted from valid training action transitions.
- The same training-fitted statistics are applied to training and validation.
- Historical latent inputs receive small Gaussian noise augmentation during
  training only. The target latent is not augmented, and validation inputs are
  not augmented.

The default historical-latent noise standard deviation is `0.01`. It can be
disabled with `--history-noise-std 0`.

A five-epoch real-data training run completed on an NVIDIA RTX 4050 Laptop GPU
with batch size 2 and 17,267 training / 2,432 validation sequence samples.
Training loss decreased from 0.749031 to 0.708946, and validation loss decreased
from 0.719835 to 0.706487. The best checkpoint and per-epoch history were saved
locally under `outputs/dit-a5-training/`. This verifies the training pipeline
on the selected real-data splits; it does not establish visual generation
quality, camera-action controllability, or long-rollout consistency.

The separate 200-step overfit diagnostic on 64 fixed samples also passed its
bounded optimization criterion. See [DiT training documentation](docs/dit-training.md)
for both experiment records and their limitations.

See [DiT training documentation](docs/dit-training.md).

## Evaluation status and metrics

### Currently available

- Training epsilon-prediction MSE loss.
- Validation epsilon-prediction MSE loss.
- Best-checkpoint selection using validation loss.
- Small-subset overfit diagnostic.
- VAE reconstruction evaluation tooling.

The training history records train and validation losses. Validation loss is
stochastic because diffusion noise and timesteps are sampled; small changes
between evaluations should not be treated as definitive improvements.

### Planned after sampling and paired generation are available

- PSNR and SSIM for paired generated/reference frames.
- LPIPS for perceptual frame similarity.
- FVD for generated/reference video distributions.
- Temporal consistency measures across autoregressive frames.
- Action adherence checks, including left-versus-right camera movement.
- Runtime measurements such as generation FPS, per-frame latency, and GPU
  memory usage.

Accuracy, precision, recall, and F1 are classification metrics. They are not
direct metrics for the current continuous diffusion-noise regression objective.
They may become relevant if a separate action-recognition evaluator is added.

No PSNR, SSIM, LPIPS, FVD, action-adherence, or long-rollout consistency scores
are currently claimed.

## Setup

Python 3.13 is the current development environment.

```bash
git clone https://github.com/Chetan-code-lrca/world-forge.git
cd world-forge
git switch chetan
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
```

Install a PyTorch build compatible with your CUDA environment before GPU
encoding or training. Model weights download from Hugging Face on first use.

## Common commands

Compute per-channel latent statistics from the training split:

```bash
PYTHONPATH=src python scripts/compute_latent_stats.py
```

Run the small-subset overfit diagnostic:

```bash
PYTHONPATH=src python scripts/overfit_dit.py
```

Run a bounded one-epoch smoke test:

```bash
PYTHONPATH=src python scripts/train_dit.py \
  --epochs 1 \
  --batch-size 1 \
  --max-train-batches 1
```

Run training with the default historical-latent augmentation:

```bash
PYTHONPATH=src python scripts/train_dit.py \
  --epochs 5 \
  --batch-size 1 \
  --workers 0
```

Disable historical-latent augmentation:

```bash
PYTHONPATH=src python scripts/train_dit.py \
  --epochs 5 \
  --batch-size 1 \
  --workers 0 \
  --history-noise-std 0
```

Training outputs are written under the selected output directory (default:
`outputs/dit/`), including `best.pt` and `history.json`. These outputs must
not be committed.

## Validation status

- Dataset split generation and cross-split leakage checks are tested.
- The selected 22-episode latent dataset is fully encoded and indexed.
- Train, validation, and test split membership is preserved.
- Real-data latent sequence dataset sizes were inspected:
  17,267 training samples and 2,432 validation samples.
- The default history shape is `[4, 16, 45, 80]`; the target shape is
  `[16, 45, 80]`.
- A five-epoch real-data DiT run completed on an NVIDIA RTX 4050 Laptop GPU
  with batch size 2. Training loss decreased from 0.749031 to 0.708946;
  validation loss decreased from 0.719835 to 0.706487.
- The best checkpoint was saved locally at
  `outputs/dit-a5-training/best.pt`; per-epoch metrics are in the ignored
  `outputs/dit-a5-training/history.json`.
- A separate 200-step fixed-subset overfit diagnostic completed. Its first
  10-step mean loss was 1.287458 and its last 10-step mean loss was 0.997122.
- The complete project test suite passed with 107 tests after the A4 changes;
  the five-epoch training run is a separate experiment, not a new test-suite run.
- Python compilation checks passed for the training and helper scripts.

These checks validate data handling and training code paths. They do not
establish full-dataset training quality or generation quality.

## Milestones

| Milestone | Status |
|---|---|
| VPT dataset inventory and preprocessing | Implemented |
| Wan VAE integration | Implemented |
| Episode-level 18/2/2 splits | Implemented |
| Selected 22-episode latent encoding | Complete |
| Latent indexing and sequence dataset | Implemented and tested |
| Training-only latent normalization | Implemented and tested |
| Training-only action normalization | Implemented and tested |
| Historical-latent noise augmentation | Implemented and tested |
| Small-subset DiT overfit diagnostic | Passed |
| Five-epoch real-data DiT training baseline | Completed; generation quality not yet evaluated |
| DDIM sampling | Pending |
| Autoregressive rollout | Pending |
| Left/right camera controllability | Pending |
| 30+ frame object consistency | Pending |
| PSNR/SSIM/LPIPS/FVD generated-output evaluation | Pending |
| Few-step/consistency distillation | Pending |
| React/WebRTC playground | Pending |

## Development workflow

Use your personal branch and do not push directly to `main`.

```bash
git switch chetan
git pull --ff-only origin chetan
git status --short --branch
```

Commit source code, tests, and documentation only. Never commit raw videos,
Parquet datasets, generated latent tensors, normalization statistics,
checkpoints, credentials, virtual environments, or temporary outputs.
