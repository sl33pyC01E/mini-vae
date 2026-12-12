# Mini VAE research lab

I built this small autoencoder lab to test how compact visual encoders could be trained on procedural images and clips. It includes the generator, static and temporal trainers, and finite scalar quantization experiments.

**Example result:** This clip is a qualitative example from the synthetic-training experiment. It shows the experiment output, not performance on unseen real video.

https://github.com/user-attachments/assets/0383eec9-56f2-41f1-9900-1edf918610ae

**Why it matters:** Generating data during training lets me change the patterns and motion a codec sees, then inspect what it keeps or loses. The [generator](synthyper/generator.py) and [temporal trainer](synthyper/train_video.py) are the quickest way into the experiment. Separate local-data tests are in [`gutted/`](gutted/).

## Source entry points

- [`model.py`](model.py): autoencoder implementation.
- [`fsq.py`](fsq.py): finite scalar quantization experiments.
- [Synthyper GUI](synthyper/gui.py): from the repository root, run `python -m synthyper.gui` in an environment with the project dependencies. The legacy [`gui.bat`](gui.bat) points to an untracked root-level `gui.py`; use the module entry point in this checkout.

These are source entry points, not a validated clean-install procedure.
