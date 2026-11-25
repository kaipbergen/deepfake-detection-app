# Dev Log

## 2026-11-25

- Replaced `deepfake_model.py`: it was a leftover TensorFlow/Keras + Xception
  training script from an earlier experiment, completely unrelated to the
  ViT-B/16 + PyTorch architecture described in the README and actually used
  by `app.py` (and present in `Untitled1.ipynb`). Rewrote it as a proper
  PyTorch/timm training script with the same partial layer-freezing scheme,
  plus CLI args and checkpoint saving.
- Split `app.py` into a thin Gradio UI and a new `inference.py` module
  (model loading, preprocessing, prediction). `app.py` previously had model
  weight loading commented out, so the demo always served predictions from
  an untrained, randomly-initialized model with no indication of that.
  `inference.py` now warns clearly when no checkpoint is found and supports
  a `DEEPGUARD_WEIGHTS` env var to point at a trained `.pth` file.
- Added `requirements.txt` / `requirements-dev.txt`, a pytest suite covering
  preprocessing/inference shapes and the layer-freezing logic, and a GitHub
  Actions workflow to run the suite on push/PR.
- Local note: this machine's Homebrew Python (3.11/3.14) has a broken
  `pyexpat`/`libexpat` link and a sandboxed `platform.mac_ver()`, so `pip`
  itself cannot resolve/install packages here (unrelated to this project).
  Couldn't run `pytest` locally as a result — verified all changed files
  with `py_compile`/`ast.parse` instead, and the new CI workflow will run
  the real test suite on a clean Ubuntu runner.

### Ideas for next time

- Add a small script to download a pretrained checkpoint (e.g. from GitHub
  Releases) so `app.py` works out of the box without manual training.
- Add input validation in `inference.py`/`app.py` for non-RGB or corrupt
  uploaded images.
- Consider replacing `Untitled1.ipynb` with a documented, re-runnable
  notebook (or delete it now that its logic lives in `deepfake_model.py`).
