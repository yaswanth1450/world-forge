# Action-Conditioned DiT Training

The trainer implements epsilon prediction for the existing `ActionConditionedDiT`.
It samples diffusion timesteps, adds Gaussian noise to the target latent using
a linear variance-preserving beta schedule, and minimizes MSE between predicted
and actual noise.

## Dataset selection

The trainer reads the episode-level manifest and `splits.json`. It never
reassigns episodes and never uses test episodes for training or validation.
Only episodes with existing latent metadata are loaded; unencoded episodes
remain in their original split and are skipped until encoded.

Both train and validation splits must contain at least one encoded episode.
With the current two latent episodes, verify that one belongs to train and one
to validation. If either split is missing an encoded episode, encode an episode
from that split; do not move an episode between splits.

## Run

From the repository root with the project environment activated:

```bash
python scripts/train_dit.py --epochs 5 --batch-size 1 --workers 0
```

For a one-epoch bounded smoke run:

```bash
python scripts/train_dit.py --epochs 1 --batch-size 1 --max-train-batches 1
```

The compact default DiT is intended as an initial baseline for constrained
GPUs. Monitor GPU memory. Outputs are written to `outputs/dit/best.pt` and
`outputs/dit/history.json`; checkpoints must not be committed.

## Limitations

- Uses raw saved Gaussian-mean latents; no additional latent normalization.
- Implements training only. DDIM sampling, autoregressive rollout and
  consistency distillation are not implemented here.
- A smoke run verifies code execution, not model quality.
- The validation loss samples fresh noise and timesteps, so assess trends over
  several epochs rather than interpreting a single value.
