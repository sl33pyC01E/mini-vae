# SynthyperVAE Implementation Plan

## Stage 1: 2D Static Generator

### Module: synthyper/generator.py

Core class `SynthyperGenerator` that produces (B, 3, H, W) RGB tensors on GPU.
No disk I/O. Called directly in the training loop as a drop-in for the dataloader.

### Components to build:

**1. Shape primitives (signed distance functions in PyTorch)**
- Circle: `sqrt((x-cx)^2 + (y-cy)^2) - r`
- Rectangle: `max(abs(x-cx) - w/2, abs(y-cy) - h/2)`
- Triangle: analytical SDF for arbitrary triangle
- Ellipse: approximate SDF
- All operate on a coordinate grid (meshgrid), batched

**2. Size sampler**
- Power-law distribution: `r = r_min * (r_max/r_min)^U` where U ~ Uniform(0,1)
- Parameterized by alpha (default 3.0), r_min, r_max

**3. Texture fill per shape**
- Flat color (baseline, fast)
- Multi-octave Perlin noise (via FFT: random phase + controlled amplitude spectrum)
- Voronoi (nearest seed point distance field)
- Gradient (linear ramp at random angle)
- Selection: random per shape, weighted by desired distribution

**4. Edge softness**
- Hard: step function on SDF (SDF < 0 = inside)
- Soft: sigmoid with controllable width: `sigmoid(-SDF / softness)`
- Textured: multiply boundary region by noise pattern

**5. Color sampling**
- HSV space: H uniform [0,1], S biased high (beta distribution), V biased mid-high
- Convert to RGB on GPU
- Optional: game palette mode (sample from extracted game color histograms)

**6. Occlusion compositing**
- Back-to-front rendering (painter's algorithm)
- Each shape's alpha mask composited onto canvas
- `canvas = canvas * (1 - alpha) + shape_color * alpha`

**7. Batch generation**
- Generate B images in parallel using batched tensor ops
- Target: 1000+ images/sec at 360x640 on 4090

### API:

```python
gen = SynthyperGenerator(
    height=360, width=640,
    n_shapes_range=(200, 2000),
    alpha=3.0,
    r_min=1, r_max=320,
    texture_probs={"flat": 0.3, "perlin": 0.3, "voronoi": 0.2, "gradient": 0.2},
    edge_probs={"hard": 0.5, "soft": 0.3, "textured": 0.2},
    color_mode="hsv_game",
    device="cuda",
)

batch = gen(batch_size=8)  # (8, 3, 360, 640) on GPU
```

### Integration with training:

Replace the dataset/dataloader with the generator:
```python
for step in range(total_steps):
    batch = gen(batch_size=args.batch_size)  # no disk I/O
    recon, latent = model(batch.unsqueeze(1))  # add temporal dim T=1 for static
    loss = F.mse_loss(recon.squeeze(1), batch)
    ...
```

### What to measure:

- Reconstruction loss convergence rate vs real data
- Latent space structure (PCA/UMAP of latent vectors)
- Transfer: freeze encoder, fine-tune decoder on real game frames
- Visual quality of reconstructions on synthetic data
- Edge sharpness metric (gradient magnitude at boundaries)

---

## Stage 2: Temporal (future)

Add motion to existing shapes:
- Linear velocity + acceleration per shape
- Simple collision physics (bounce off walls, other shapes)
- Texture transitions (fade, blend, swap)
- Shape lifecycle (spawn, exist, despawn)
- Camera motion (pan, zoom) via coordinate transform

Output: (B, T, 3, H, W) video clips, same API.

---

## Stage 3: Spatiotemporal 3D (future)

Simple 3D renderer:
- Primitive meshes (spheres, cubes, planes)
- Known camera with intrinsics
- Point lights, directional lights
- Output: RGB + depth buffer + normal buffer + optical flow + segmentation mask
- All channels are ground truth, zero labelling cost

---

## File Structure

```
synthyper/
  CONCEPT.md          # high-level concept
  RESEARCH.md         # research summary
  PLAN.md             # this file
  generator.py        # Stage 1: 2D static generator
  train_synthyper.py  # training script using generator
  benchmark.py        # generation speed + quality benchmarks
```

---

## Build Order

1. generator.py - SDF primitives (circle, rect, triangle)
2. generator.py - power-law size sampling + position sampling
3. generator.py - flat color compositing (dead leaves baseline)
4. benchmark.py - measure generation speed
5. train_synthyper.py - basic training loop with MiniVAE
6. Verify: does it converge? What does the latent space look like?
7. generator.py - add texture fills (Perlin via FFT)
8. generator.py - add edge softness control
9. generator.py - add HSV color sampling
10. Compare: textured vs flat, soft edges vs hard, etc.
11. Transfer test: pretrain on synthetic, fine-tune on real game data
