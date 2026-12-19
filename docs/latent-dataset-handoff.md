WorldForge: Latent Dataset Handoff Specification

1. Purpose

This document defines the current latent-data interface produced by the WorldForge VAE pipeline.

It provides the DiT integration team with information about:

- The pretrained VAE checkpoint.
- Latent tensor dimensions and representation.
- Temporal encoding behavior.
- Dataset sequence structure.
- Action-conditioning inputs.
- Known limitations and integration considerations.

This document describes the currently implemented pipeline. It does not imply that action-conditioned generation has already been validated.

2. VAE Configuration

Property| Current value
Model| Wan2.1-T2V-1.3B
Checkpoint| Wan-AI/Wan2.1-T2V-1.3B-Diffusers
VAE implementation| AutoencoderKLWan
Latent channels| 16
Input resolution| 640 × 360
Latent resolution| 80 × 45
Spatial compression| 8×
Input frame rate| 20 FPS
Latent representation| Raw Gaussian mean
Input normalization| pixel / 127.5 - 1.0

3. Latent Representation

Each encoded latent frame has the shape:

"[16, 1, 45, 80]"

The dimensions represent:

- 16 latent channels.
- 1 temporal latent position per saved file.
- 45 latent height.
- 80 latent width.

The current encoder saves the Gaussian mean produced by the VAE's quantization convolution.

Important: These saved latents are raw Gaussian means. They are not normalized using the Wan pipeline's per-channel "latents_mean" and "latents_std".

The DiT integration must preserve this convention. Do not apply an additional inverse normalization when decoding these saved latents.

4. Temporal Encoding Convention

The encoder processes:

- The first source frame individually.
- Subsequent source frames in groups of four.

The resulting temporal mapping is:

- Latent 0 corresponds to source frame 0.
- Latent 1 corresponds to source frames 1–4.
- Latent 2 corresponds to source frames 5–8.
- Each subsequent latent represents the next group of four source frames.

Five latent frames produce 17 decoded video frames.

The decoder maintains its causal feature cache across sequential latent frames.

5. Current Dataset Status

The current VPT dataset experiment contains:

- 2 complete episodes.
- 11,716 source frames.
- 640 × 360 resolution.
- 20 FPS.
- 2,931 encoded latent frames.
- 2,676 valid latent training sequences after filtering.

Raw video and latent arrays are stored outside Git.

6. Sequence Dataset Interface

The current sequence loader produces the following tensors in a tested batch:

Tensor| Shape| Description
history_latents| "[2, 4, 16, 45, 80]"| Previous four latent frames
history_actions| "[2, 3, 22]"| Historical action vectors
target_latent| "[2, 16, 45, 80]"| Next latent-frame target
target_action| "[2, 22]"| Action associated with the target transition

The batch dimension is 2 in this example.

The intended learning task is to predict the next latent representation conditioned on previous latent history and action information.

7. Action Conditioning

The current action representation contains 22 dimensions:

- Camera pitch and yaw.
- Forward and backward movement.
- Left and right strafing.
- Jump, sneak and sprint.
- Attack, use and drop.
- Inventory interaction.
- Hotbar selection.

The authoritative dimension mapping is maintained in:

"docs/action-schema.md"

Important distinction:

- A/D correspond to left/right strafing.
- Mouse yaw corresponds to camera left/right rotation.

The action convention is:

"frame[i] + action[i] -> frame[i+1]"

8. Integration Considerations for DiT

The DiT implementation should account for:

1. Latent channel count: 16.
2. Spatial dimensions: 45 × 80.
3. Temporal history length: currently 4 latent frames.
4. Action dimension: 22.
5. Raw Gaussian-mean latent representation.
6. Consistent latent normalization between training and inference.
7. Correct temporal ordering of latent and action histories.

Any normalization introduced for DiT training must be explicitly documented and consistently reversed before passing predicted latents to the VAE decoder.

9. Known Limitations

- The current dataset experiment contains only two episodes.
- A train/validation split has not yet been established.
- Visual alignment between camera-turn actions and resulting video motion is still under validation.
- Explicit verified object-pickup and obstacle-avoidance labels are not currently available.
- VAE reconstruction quality does not establish action-conditioned generation accuracy.
- Long-horizon autoregressive consistency has not yet been evaluated.

10. Current Validation Status

The following checks have been completed:

- VAE checkpoint loading and encoding.
- Latent shape verification.
- Sequence loader shape verification.
- Five-clip reconstruction evaluation.
- PSNR and SSIM calculation.
- Visual inspection of original and reconstructed frames.
- Automated test suite: 58 tests passed.

The next integration milestone is to validate action-conditioned latent prediction and camera controllability.

---

Document status: Initial engineering handoff specification.

Last updated: 17 December 2026.

Scope: Existing VAE and latent dataset pipeline only. No claims of completed DiT training or generation.