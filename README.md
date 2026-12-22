# WorldForge 🌍

### Action-Conditioned Generative World Model

WorldForge is an experimental generative world model that predicts future visual observations from previous observations and actions.

The primary dataset is OpenAI VPT Minecraft Contractor data: first-person gameplay video paired with keyboard and mouse annotations. The current focus is a reliable video-to-latent and action-sequence pipeline; action-conditioned generation quality is not yet established.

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

The React/WebRTC playground and few-step sampler remain future milestones.

## Implemented components

- VPT episode manifest and split tooling.
- 22-dimensional keyboard/mouse action representation.
- Frame-to-next-frame action convention and temporal action aggregation.
- Wan2.1-T2V-1.3B streaming VAE encoder.
- Raw Gaussian-mean latent storage.
- Composite episode IDs and validated latent indexing.
- Latent sequence dataset and initial DiT training baseline.
- VAE reconstruction evaluation.

## Dataset conventions

- Videos: 640×360, approximately 20 FPS.
- VAE: `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`.
- Latents: 16 channels, 45×80 spatial dimensions.
- Each saved array: `[16, 1, 45, 80]`.
- Representation: raw Gaussian mean; no Wan per-channel latent normalization.
- Temporal encoder: first frame individually, then groups of four.
- Actions: camera deltas summed per latent transition; binary controls averaged.

See [latent dataset handoff](docs/latent-dataset-handoff.md) and [action schema](docs/action-schema.md).

## Splits and data policy

The selected manifest has 22 composite episode IDs. The reproducible split uses seed 18: 18 train, 2 validation, 2 test. The two previously encoded episodes are fixed to train and validation. Raw videos, Parquet data, latents, checkpoints, and generated reports remain local and Git-ignored.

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

Install a PyTorch build compatible with your CUDA environment before GPU encoding. Model weights download from Hugging Face on first use.

## Validation status

- Split generator and cross-split leakage guard are tested.
- One VAE benchmark on RTX 4050: 1,134 source frames to 285 latents in 170.65 seconds; 31.35 MiB output; peak PyTorch allocated 2,138.52 MiB and reserved 2,614 MiB.
- This one-episode benchmark is not a performance guarantee for all episodes.
- Visual/action alignment analysis was inconclusive; camera controllability is not proven.
- Full 22-episode encoding and real-data DataLoader validation remain pending local verification.
- Real-data DiT training, DDIM sampling, 30+ frame object consistency, and real-time WebRTC generation are not claimed as complete.

## Milestones

| Milestone | Status |
|---|---|
| VPT dataset inventory and preprocessing | Implemented |
| Wan VAE integration | Implemented |
| Episode-level 18/2/2 splits | Implemented |
| Single-episode benchmark | Measured |
| Complete selected latent dataset | In progress |
| Real-data DiT DataLoader and training validation | Pending |
| DDIM/autoregressive rollout | Pending |
| Left/right camera controllability | Pending |
| 30+ frame object consistency | Pending |
| React/WebRTC playground | Pending |

## Development workflow

Use your personal branch and do not push directly to `main`.

```bash
git switch chetan
git pull --ff-only origin chetan
git status --short --branch
```

Commit source, tests, and documentation only. Never commit raw videos, Parquet datasets, generated latent tensors, model checkpoints, credentials, virtual environments, or temporary outputs.
