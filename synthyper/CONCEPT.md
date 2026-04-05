# SynthyperVAE

Synthetic hyperparameter-controlled VAE pretraining. No data collection, no labelling.

## Core Idea

Train a VAE (and potentially the full world model pipeline) on procedurally generated
synthetic video data before fine-tuning on real game footage.

## Data Generation

Procedural generator creates video frames with:
- Geometric primitives: circles, rectangles, lines, polygons
- Natural and artificial sub-textures within each shape
- Occlusion and overlap relationships between shapes
- Varying backgrounds and color distributions

## Temporal Dynamics

Extend to video sequences with:
- Simple physics: velocity, acceleration, collision, bounce
- Texture transitions: fading, emerging, blending
- Logical transformations: split, merge, color shift, pattern change
- Complex interactions: multi-body physics, chain reactions

## Curriculum

Generator parameters are training hyperparameters:
- Shape count, size range, velocity range
- Texture complexity (solid -> gradient -> pattern -> noise)
- Interaction frequency (collisions, occlusions)
- Transformation rate and complexity
- Frame count and temporal resolution

Start simple, ramp complexity over training.

## What the Model Learns

- Edge and boundary detection
- Texture compression
- Spatial relationships and occlusion ordering
- Object permanence (occluded objects persist)
- Motion prediction (physics trajectories)
- Temporal consistency (same object across frames)
- Cause and effect (collision -> response)

## Advantages

- Infinite data, zero collection/labelling cost
- Never overfits (fresh data every batch)
- Controllable complexity curriculum
- No domain bias from real-world pretraining
- Hyper-fast iteration (generate on the fly, no storage)
- Can pretrain the entire pipeline: VAE + flatten + world model

## Fine-tuning Path

1. Pretrain on synthetic data until temporal/spatial fundamentals converge
2. Fine-tune on real game footage (small domain adaptation step)
3. The real data teaches materials, lighting, game-specific semantics
4. The synthetic pretraining provides the structural foundation

## Open Questions

- Minimum synthetic complexity needed to transfer to real footage?
- Optimal curriculum schedule?
- Does depth/flow/semantic emerge naturally or need synthetic labels too?
- Can the procedural generator run fast enough to be online (generate per batch)?
- How much real data fine-tuning is needed after synthetic pretraining?
