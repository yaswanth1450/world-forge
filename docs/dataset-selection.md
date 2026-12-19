# WorldForge Dataset Selection

## Objective
Identify suitable datasets for training an action-conditioned generative world model.

## 1. OpenAI VPT Contractor Data

Purpose:
- First-person navigation.
- Forward and backward movement.
- Left and right turning.
- Mouse-controlled camera movement.

Data:
- Video observations.
- Keyboard and mouse actions.
- Approximately 20 Hz recording.

Source:
https://github.com/openai/Video-Pre-Training

Status: Primary candidate. Sample validation pending.

## 2. Amazon ARMBench

Purpose:
- Warehouse object identification.
- Object segmentation.
- Object picking and manipulation.
- Understanding object states before and after picking.

Data:
- Warehouse images and videos.
- Object annotations.
- Pick-and-place activity records.

Source:
https://www.armbench.com/

Status: Secondary candidate. Validate temporal and action-label availability.

## 3. TartanGround

Purpose:
- Robot navigation.
- Spatial understanding.
- Camera and environment geometry.

Source:
https://tartanair.org/tartanground/

Status: Optional candidate. Inspect action and trajectory formats.

## Dataset Strategy

VPT:
Primary source for action-conditioned navigation.

ARMBench:
Supplementary source for warehouse object understanding and manipulation.

TartanGround:
Potential supplementary source for spatial navigation.

Final selection will depend on sample inspection, action availability, temporal consistency and mentor approval.
