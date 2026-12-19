# Week 2 — VPT Data Scale-up Plan

## Objective

Expand the existing VPT training dataset to provide the DiT training workstream
with more action-conditioned video sequences while preserving episode-level
separation and reproducibility.

## Verified Starting Point

- Two VPT episodes have been downloaded and VAE-encoded.
- The selected VAE is Wan2.1-T2V-1.3B.
- Saved latents are raw Gaussian means with 16 channels and spatial dimensions
  45x80.
- The existing reconstruction evaluation is documented in
  [VAE reconstruction quality check](vae-reconstruction.md).

These facts describe the current baseline; they do not establish that the
dataset is sufficient for DiT training.

## Planned Work

### 1. Dataset inventory

- Audit the `vpt_contractor` repository using Hugging Face repository metadata.
- Identify episodes with both video (`.mp4`) and action annotations (`.parquet`).
- Select 20 additional candidate episodes, distributed across different
  folders rather than choosing consecutive episodes.
- Record exact file sizes from repository metadata.
- Check episode identifiers and paths to avoid ambiguous video/annotation
  pairings.

No additional episodes have been downloaded as part of this planning stage.

### 2. Encoding benchmark and capacity estimate

Before scaling up, measure the existing encoding pipeline using an already
downloaded episode, subject to approval.

Record:
- Encoding wall-clock time per episode.
- Peak GPU memory allocated and reserved.
- Video storage per episode.
- Encoded latent storage per episode.

Use measured values to estimate the time and storage required for the
additional episodes. Estimates must be distinguished from measured results.

### 3. Episode-level data split

Keep all frames from an episode in exactly one split. Never split individual
frames from the same episode across training, validation, and test sets.

Proposed configuration:
- Seed: 42.
- Target proportions: approximately 80% train, 10% validation, 10% test.
- Split manifest: `splits.json`.

The final episode count and split assignments must be confirmed after the
inventory is complete. For 22 total episodes, a practical allocation is
18 train, 2 validation, and 2 test.

### 4. Data integrity checks

Before training:
- Confirm each selected episode has its expected video and annotation files.
- Verify frame and action counts and timestamp consistency.
- Check that split membership is mutually exclusive.
- Record the dataset manifest and split seed.
- Keep raw datasets and generated latent outputs out of Git.

## Approval Gates

Do not begin bulk downloading, encoding, or split generation until the
following have been reviewed:

1. Candidate episode list and exact repository file sizes.
2. Encoding benchmark and GPU memory measurements.
3. Estimated storage requirements against available disk capacity.
4. Proposed episode-level split.

## Status

| Work item | Status |
|---|---|
| Initial two-episode baseline | Complete |
| Repository metadata inventory | Pending |
| Twenty additional episode candidates | Pending review |
| Encoding benchmark | Pending approval |
| Storage and runtime estimate | Pending measurements |
| Episode-level split manifest | Proposed; not generated |
| Bulk download and encoding | Not started |

## Scope Boundaries

This plan does not change the VAE, DiT architecture, action schema, temporal
alignment analysis, or dataset selection strategy. Other datasets remain
outside this scale-up task.
