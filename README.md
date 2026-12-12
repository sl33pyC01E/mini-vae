# Mini VAE research lab

This is an experimental small-autoencoder workspace. The [procedural generator](synthyper/generator.py) and [static trainer](synthyper/train_synthyper.py) support training on synthetic images generated as training runs; the [temporal trainer](synthyper/train_video.py) extends the work to clips. Separate local-data experiments are under [`gutted/`](gutted/).

The clip below is a qualitative example from the synthetic-training experiment, not a benchmark or a claim about performance on unseen real video.

https://github.com/user-attachments/assets/0383eec9-56f2-41f1-9900-1edf918610ae

## Source entry points

- [`model.py`](model.py): autoencoder implementation.
- [`fsq.py`](fsq.py): finite scalar quantization experiments.
- [Synthyper GUI](synthyper/gui.py): from the repository root, run `python -m synthyper.gui` in an environment with the project dependencies. The legacy [`gui.bat`](gui.bat) points to an untracked root-level `gui.py`; use the module entry point in this checkout.

These are source entry points, not a validated clean-install procedure.
