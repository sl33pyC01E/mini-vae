# SynthyperVAE 9ch Synthetic Training Plan

## Concept

Train the VAE on synthetic 9ch data where each channel is a simplified
approximation of the real label, generated procedurally alongside the RGB.

## Channel Layout: RGB(3) + depth(1) + flow(2) + semantic(3)

### Channel 0-2: RGB
Same as current synthyper output. Primary visual content.

### Channel 3: Depth (synthetic)
- Take the RGB canvas and convert to grayscale
- Remove texture detail (heavy blur or flat-shade per shape)
- Apply a top-to-bottom gradient (sky=white/far, ground=dark/near)
- Shapes closer to bottom = darker, shapes higher = lighter
- Occluding shapes slightly darker than what they occlude
- Result: plausible depth-like single channel

### Channel 4-5: Flow (synthetic)
- Computed directly from the motion parameters
- For each pixel, the flow is the displacement from frame t to frame t+1
- Layer pan contributes background flow (uniform direction)
- Stamp motion contributes local flow at stamp positions
- Viewport pan/zoom/rotation contributes global flow field
- No estimation needed — we have ground truth motion from the recipe
- Encode as R=flow_x, G=flow_y normalized to [0,1] (same as real labels)

### Channel 6-8: Semantic (synthetic)
- Background: 2-color gradient (e.g., warm earth tones)
- Large shapes (layers): one color family (orange/pink range)
- Small/moving shapes (stamps): green-blue range
- Maps to the C-RADIO PCA intuition: green=important/moving, orange=static, blue=background
- Simple per-shape color assignment based on size/motion, not complex PCA

## Implementation

### In generator.py:
```python
def generate_sequence_9ch(self, batch_size, T=8, **kwargs):
    """Returns (B, T, 9, H, W) with synthetic multi-channel data."""
    # Generate RGB as normal
    rgb_clips = self.generate_sequence(batch_size, T, **kwargs)

    # Derive depth from RGB + shape positions
    depth = self._synth_depth(rgb_clips, scene_info)

    # Derive flow from motion parameters (exact, not estimated)
    flow = self._synth_flow(scene_info, T)

    # Derive semantic from shape assignments
    semantic = self._synth_semantic(scene_info)

    return torch.cat([rgb_clips, depth, flow, semantic], dim=2)
```

### Key insight: flow is FREE
Since we control the motion, we can compute exact per-pixel flow
without any estimation model. This is higher quality than SEA-RAFT
output and costs zero additional compute.

### Training script:
- MiniVAE with image_channels=9, output_channels=9
- Per-channel losses: RGB MSE, depth L1, flow weighted, semantic MSE
- Temporal consistency on RGB
- Resume from 3ch temporal checkpoint (inflate to 9ch)

## Benefits
- VAE learns cross-channel relationships from day one
- Flow channel is perfect ground truth (no estimation noise)
- Depth channel teaches basic spatial structure
- Semantic channel teaches object/background separation
- All free — no labelling pipeline needed
- Infinite data

## Open questions
- Does synthetic depth transfer to real DA3 depth?
- Does the simplified semantic (color-by-role) transfer to C-RADIO PCA?
- Should depth be per-shape z-order or smooth gradient?
- How much does the flow quality matter vs having it at all?
