# VAE Reconstruction Quality Check

## Scope

This check evaluates the existing Wan VAE checkpoint on five fixed windows
from VPT episodes 0 and 1. It does not train a model, change the dataset,
perform action alignment, or create dataset splits.

## Checkpoint and verified configuration

- Checkpoint: `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`, subfolder `vae`.
- Implementation: `AutoencoderKLWan`.
- Diffusers: `0.35.2`.
- PyTorch: `2.15.0+cu132`.
- Latent channels: 16.
- Source frame size: 640x360 RGB.
- Latent spatial size: 80x45.
- Spatial compression: 8x.
- Encoder input: `[1, 3, T, 360, 640]`, NCTHW, normalized with
  `pixel / 127.5 - 1.0`.
- Saved representation: raw Gaussian mean from `quant_conv`, shape
  `[16, 1, 45, 80]` per file.
- The checkpoint config provides per-channel `latents_mean` and
  `latents_std`; it has no `scaling_factor`.

### Latent normalization convention

The project encoder saves the raw Gaussian mean from `quant_conv` without
applying Wan pipeline latent normalization.

Wan's I2V pipeline normalizes encoded latents as:

`normalized_latent = (raw_latent - latents_mean) / latents_std`

The pipeline reverses that transform before VAE decoding. This project does
not apply that inverse transform because its saved latent files are already
raw Gaussian means. The reconstruction script passes them directly through
`post_quant_conv` and the decoder.

The decoder output is clamped to `[-1, 1]` and converted to RGB uint8.

## Temporal alignment

The installed encoder processes one initial frame followed by groups of four.
The decoder test confirmed that five latent frames produce 17 decoded frames.

The reconstruction script preserves the decoder's causal feature cache
across sequential latent frames. It maps latent 0 to source frame 0 and
each subsequent latent to the next four source frames.

Episode 1 contains two repeated final frames in its encoded padding. The
selected windows are before that padding and contain only real source frames.

## Selected windows

| Clip | Episode | Source frames | Reason |
|---|---:|---:|---|
| Start | 0 | 0–39 | Beginning of episode |
| Middle | 0 | 2880–2919 | Middle of episode |
| End | 0 | 5720–5759 | Near end of episode |
| Camera turn | 1 | 2230–2269 | Highest absolute yaw activity in scanned windows |
| Inventory | 1 | 2640–2679 | Inventory action index 12 is active |

Action values identify candidate windows only. They do not independently
prove visual action/video alignment.

## Metrics

PSNR is reported in dB. SSIM is the channel-averaged structural similarity
computed with an 11x11 Gaussian window. Metrics are averaged over all 40
frames in each clip. The worst frame is the frame with the lowest SSIM.

Corrected results were generated using direct decoding of the saved raw
Gaussian means. All five contact sheets were visually reviewed.

| Clip | Average PSNR (dB) | Average SSIM | Worst frame (SSIM) | Image |
|---|---:|---:|---:|---|
| Episode 0 start | 34.941 | 0.95798 | 1 (0.94193) | `episode0_start.png` |
| Episode 0 middle | 32.620 | 0.94476 | 2905 (0.90491) | `episode0_middle.png` |
| Episode 0 end | 33.513 | 0.96679 | 5726 (0.95493) | `episode0_end.png` |
| Episode 1 camera turn | 25.929 | 0.77674 | 2268 (0.69584) | `episode1_camera_turn.png` |
| Episode 1 inventory | 26.390 | 0.78174 | 2642 (0.63665) | `episode1_inventory.png` |

The run also writes `outputs/recon/metrics.json`.

### Visual review

- Episode 0: scene geometry, blocks, tools, and HUD layout are closely
  preserved in the reviewed start, middle, and end windows.
- Episode 1 camera turn: broad scene composition and objects are preserved;
  foliage, particles, and HUD details are softer.
- Episode 1 inventory: the world view and inventory layout remain recognizable,
  but small UI text and icons lose detail.

These are frame-reconstruction observations, not evidence of action-conditioned
prediction accuracy or long-horizon autoregressive consistency.

## Known limitations

A lossy VAE reconstruction can lose fine textures, small text, sharp edges,
and details affected by motion blur; the actual impact must be judged from
the generated images and measured results.
