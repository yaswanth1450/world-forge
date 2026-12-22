# WorldForge — VPT Action Schema

## 1. Source

- Dataset: OpenAI VPT Minecraft Contractor sample
- Local exploratory files: `data/raw/vpt/sample.mp4` and `sample.jsonl`
- Video: 640x360, 20 FPS
- JSONL records inspected: 6,000
- Reference implementation: GameWAM Minecraft action space and VPT converter

This document describes the current exploratory sample and converter.
It does not establish that the complete dataset has been downloaded or approved.

## 2. Action vector

The converter produces a 22-dimensional NumPy vector.

- Shape: `(22,)`
- Dtype: `float32`
- Camera dimensions: continuous values in degrees
- Remaining dimensions: binary values (0.0 or 1.0)

| Index | Action | Type |
|---:|---|---|
| 0 | Camera pitch | Continuous |
| 1 | Camera yaw | Continuous |
| 2 | Forward | Binary |
| 3 | Backward | Binary |
| 4 | Strafe left | Binary |
| 5 | Strafe right | Binary |
| 6 | Jump | Binary |
| 7 | Sneak | Binary |
| 8 | Sprint | Binary |
| 9 | Attack | Binary |
| 10 | Use | Binary |
| 11 | Drop | Binary |
| 12 | Inventory | Binary |
| 13 | Hotbar slot 1 | Binary |
| 14 | Hotbar slot 2 | Binary |
| 15 | Hotbar slot 3 | Binary |
| 16 | Hotbar slot 4 | Binary |
| 17 | Hotbar slot 5 | Binary |
| 18 | Hotbar slot 6 | Binary |
| 19 | Hotbar slot 7 | Binary |
| 20 | Hotbar slot 8 | Binary |
| 21 | Hotbar slot 9 | Binary |

## 3. Keyboard mapping

| VPT input | Output action |
|---|---|
| W | Forward |
| S | Backward |
| A | Strafe left |
| D | Strafe right |
| Space | Jump |
| Left Shift | Sneak |
| Left Control | Sprint |
| Q | Drop |
| E | Inventory |
| 1–9 | Corresponding hotbar slot |

A and D represent strafing, not camera rotation.

## 4. Mouse mapping

Camera conversion follows the inspected GameWAM reference:

`CAMERA_SCALER = 360.0 / 2400.0 = 0.15`

- Vector index 0 = `mouse.dy * 0.15` (pitch).
- Vector index 1 = `mouse.dx * 0.15` (yaw).
- Mouse button 0 = Attack.
- Mouse button 1 = Use.

Exploratory sample validation:

- Positive mouse dx correlates with positive yaw change.
- Negative mouse dx correlates with negative yaw change.
- The earlier unaligned comparison reported correlation 0.7804.
- Comparing `mouse.dx[i]` with the corresponding yaw change from record `i` to record `i+1` gives correlation 1.0000.

Therefore:
- Positive dx corresponds to a rightward camera turn.
- Negative dx corresponds to a leftward camera turn.

## 5. Temporal convention

The sample is interpreted using the transition convention:

`transition[i] = (frame[i], action[i], frame[i+1])`

The action recorded at index `i` is the action that causes the transition from `frame[i]` to `frame[i+1]`.

Ground-truth camera yaw change is calculated as:

`dyaw[i] = unwrapped_yaw[i+1] - unwrapped_yaw[i]`

Yaw is unwrapped before differencing so that angle wraparound does not create artificial large changes.

In the exploratory sample, `mouse.dx[i]` and this corresponding `dyaw[i]` have Pearson correlation 1.0000.

This establishes consistency between the recorded mouse input and recorded yaw change. It does not independently prove that the visible video motion is aligned.

## 6. Stateful conversion

The converter processes records chronologically using `VPTActionConverter`.

It maintains:
- Frame index.
- Attack-stuck state.
- Previous hotbar selection.

### Attack-stuck correction

The VPT recording can mark mouse button 0 as initially stuck.

The converter:
1. Checks the first record's `newButtons`.
2. If it equals `[0]`, suppresses attack while stuck.
3. Clears the stuck state when a fresh button-0 press appears.
4. Resumes normal attack labeling.

Exploratory sample result:

| Metric | Count |
|---|---:|
| Raw attack frames | 3,686 |
| Corrected attack frames | 3,441 |
| Suppressed frames | 245 |
| First valid attack frame | 245 |

### Hotbar transitions

The converter detects changes in the zero-based `hotbar` field.

A transition activates the corresponding one-based hotbar action for that record.

## 7. Unsupported or unverified actions

The current 22-D vector does not represent:

- Mouse button 2 (`pickItem`).
- `swapHands` (F).
- Generic object pickup.
- Explicit obstacle avoidance.

Escape-key GUI handling from the reference converter is also not implemented in the current converter.

These limitations must not be hidden by relabeling unrelated actions.

## 8. Exploratory sample validation

| Metric | Result |
|---|---:|
| Records processed | 6,000 |
| Output dimensions | 22 |
| Output dtype | float32 |
| Nonzero pitch records | 2,442 |
| Nonzero yaw records | 2,224 |
| Forward activations | 1,241 |
| Backward activations | 12 |
| Left strafe activations | 195 |
| Right strafe activations | 151 |
| Corrected attack activations | 3,441 |

Validation completed successfully on the exploratory JSONL sample.

Unit tests: 12 passed.

## 9. Remaining validation

The following work is not yet complete:

- Verify visual frame/action alignment using independent video-motion measurements.
- Compare camera yaw changes against optical flow and phase correlation.
- Repeat semantic alignment checks on additional full episodes.
- Verify the action mapping against the complete dataset schema.
- Inspect GUI and inventory transitions.
- Establish clip-level train/validation splits.
- Confirm dataset licensing and mentor approval.
- Decide how the project will handle unsupported pickup and obstacle-avoidance requirements.

Do not treat this exploratory sample as a fully validated training dataset.
