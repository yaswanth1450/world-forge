
# WorldForge Dataset Requirements

## Objective
Prepare action-labelled video data for training the WorldForge generative world model.

## Required Actions
- MOVE_FORWARD
- MOVE_BACKWARD
- TURN_LEFT
- TURN_RIGHT
- PICK_OBJECT
- AVOID_OBSTACLE

## Dataset Requirements
- Consecutive video frames.
- Corresponding keyboard or robot action labels.
- Correct frame-action alignment.
- Consistent objects across consecutive frames.
- Sufficient examples of each action.

## Initial Dataset Candidate
OpenAI VPT Minecraft Contractor Data.

Potential use: First-person navigation and keyboard/mouse action learning.

## Validation Tasks
- Inspect video samples.
- Verify action labels and timestamps.
- Check dataset licensing and availability.
- Identify missing warehouse manipulation actions.
- Evaluate suitability before final selection.

## Current Status
Dataset selection and preprocessing are pending validation.
