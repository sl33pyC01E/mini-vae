# SynthyperVAE Research Summary

## Dead Leaves Models

**What:** Stochastic occlusion-based image model (Matheron 1968). Drop random opaque shapes
with power-law size distribution onto a canvas. Each shape occludes what's below.

**Why it works:** With size exponent alpha=3, reproduces the 1/f^2 power spectrum of natural
images exactly. Creates T-junctions (depth/occlusion cues), heavy-tailed gradient distributions,
and edges at all scales. Multiplicative/nonlinear model, unlike additive noise.

**Proven results (Baradad et al., NeurIPS 2021-2022, MIT):**
- Dead leaves + SimCLR on ResNet-50: ~45% ImageNet linear probe
- Composed procedural programs: ~56% ImageNet linear probe
- Outperformed Gaussian noise, Perlin noise, simple fractals
- Adding texture-filled shapes improved results further
- Code: github.com/mbaradad/learning_with_noise

**Key parameters:**
- Size distribution: power law, exponent alpha=3 (matches natural images)
- Shape count: 200-2000 per image
- Min radius: ~1-2px, max radius: ~half image width
- Color: uniform random per shape (or texture-filled for better results)
- GPU generation via OpenGL shaders or PyTorch tensor ops

**What it doesn't capture:** Semantic structure, texture within objects (unless added),
contour continuity, smooth curves.

---

## Fractal Pretraining (FractalDB)

**What:** IFS (Iterated Function Systems) rendered as images, used for supervised pretraining.
Each fractal category = fixed set of affine transforms. Instances vary rotation, color, crop.

**Key papers:**
- Kataoka et al., "Pre-training without Natural Images" (ACCV 2020, IJCV 2022)
- Nakashima et al., "Can Vision Transformers Learn without Natural Images?" (AAAI 2022)
- ExFractalDB / RCDB (CVPR 2022) - evolutionary search for optimal fractal params
- VisualAtom (IJCV 2024) - combined procedural primitives outperform single types

**Results (fine-tuning accuracy):**

| Pretraining    | CIFAR-10 | CIFAR-100 | vs ImageNet gap |
|----------------|----------|-----------|-----------------|
| Scratch        | ~93%     | ~74%      | baseline        |
| FractalDB-1k   | ~95.5%   | ~78.5%    | 60% closed      |
| FractalDB-10k  | ~96%     | ~79.5%    | 65% closed      |
| ExFractalDB-21k| ~97%     | ~82%      | 80% closed      |
| ImageNet-1k    | ~97%     | ~82.5%    | target          |

ViTs benefit more than CNNs from fractal pretraining (more data-hungry).

**Best fractal types (ranked):**
1. IFS fractals (2-8 affine transforms per category)
2. ExFractalDB (evolutionary search for diversity)
3. RCDB / contour-based (surprisingly competitive, simpler)
4. L-systems (comparable but less studied)
5. Mandelbrot/Julia (limited parameter diversity)

**Key finding:** More categories > more instances per category. Diverse geometric
structure matters more than fractal self-similarity specifically.

**No temporal/video fractal work exists.** Animated IFS interpolation is unexplored.

---

## Procedural Image Generation for VAE Training

### Geometric Primitives (ranked by feature learning value)
1. **Circles/ellipses** - curvature detection, scale invariance
2. **Rectangles/squares** - axis-aligned edges, corners
3. **Triangles** - junction detection (T/Y-junctions), occlusion reasoning
4. **Bezier curves/splines** - smooth contour features, better transfer than rectilinear
5. **Random polygons** - diminishing returns past 6-8 vertices
6. **Overlapping shapes** - MORE important than shape type itself

### Texture Methods (ranked by training signal)
1. **Multi-octave Perlin/Simplex noise** (4-8 octaves) - covers multiple frequencies
2. **Random Fourier features** - precise frequency control, match 1/f^beta spectrum
3. **Gabor patches** - V1 simple cell receptive fields, good orientation selectivity
4. **Voronoi tessellations** - region segmentation, boundary detection
5. **Reaction-diffusion** - organic patterns but expensive to generate
6. **Wavelet noise** - matches sparse coding hypothesis

### Edge Types (distribution for training)
- **Hard edges: 40-50%** - highest information, primary reconstruction quality metric
- **Soft gradients: 20-30%** - prevents posterization, teaches smooth interpolation
- **Textured boundaries: 20-30%** - most "natural," hardest for autoencoders

### Spatial Frequency Coverage
- Natural images: 1/f^beta power spectrum, beta ~1.0-2.0 (typically 1.4)
- Training set should cover beta from 0.5 (high-freq rich) to 2.5 (low-freq dominated)
- Low freq (<4 cycles): luminance, coarse structure
- Mid freq (4-32 cycles): texture and shape info, core challenge for VAEs
- High freq (>32 cycles): fine texture, critical for perceptual quality

### Color Distribution
- HSV sampling better than RGB for perceptual coverage
- Game footage uses more saturated, wider-gamut colors than natural photos
- Include both earth tones (natural) and high saturation (game art)

### VAE-Specific Considerations
- Optimal training set maximizes entropy of reconstruction difficulty
- Need full range: flat color (easy) -> structured texture (medium) -> complex noise (hard)
- Rate-distortion theory: training data should match frequency characteristics of target domain
- VQGAN/VQVAE codebook quality depends on diversity more than volume
- Edge sharpness is the #1 failure mode of VAEs - hard edges are critical

---

## Generation Speed

**GPU (PyTorch tensor ops):** 5,000-50,000 images/sec at 256x256
- Signed distance functions for shapes
- FFT for spectral noise
- No CPU-GPU transfer, no dataloader bottleneck

**Libraries:**
- PyTorch native (fastest, stays on GPU)
- Kornia (differentiable augmentations)
- Taichi Lang (compiles to CUDA/Vulkan, built-in SDF/noise support)
- NVIDIA Warp (custom GPU kernels)

**On-the-fly generation eliminates storage entirely.**

---

## Synthesis: SynthyperVAE Stage 1 Recipe

### Dead Leaves backbone + enrichments:
1. Mixed primitives: circles, rectangles, triangles, bezier curves
2. Power-law size distribution (alpha=3)
3. 200-2000 shapes per image
4. Texture fills per shape: multi-octave Perlin, Voronoi, random Fourier
5. Edge diversity: hard/soft/textured boundaries (40/30/30 split)
6. HSV color sampling, game-palette biased (more saturated)
7. Frequency spectrum: controlled 1/f^beta, beta varied 0.5-2.5
8. All PyTorch tensor ops, on-GPU, generated per-batch
9. No storage needed

### Transfer path:
1. Pretrain VAE on synthetic data until spatial compression converges
2. Fine-tune on real game footage (domain adaptation)
3. Synthetic pretraining teaches: edges, textures, occlusion, compression
4. Real data teaches: materials, lighting, game-specific semantics

### Key references:
- Baradad et al., "Learning to See by Looking at Noise" (NeurIPS 2021)
- Baradad et al., "Procedural Image Programs for Representation Learning" (NeurIPS 2022)
- Kataoka et al., "Pre-training without Natural Images" (ACCV 2020, IJCV 2022)
- Takashima et al., "VisualAtom" (IJCV 2024)
- Lee et al., "Occlusion Models for Natural Images" (IJCV 2001)
