# Dev Log

## 2026-11-27

- **Security:** found a real Kaggle API key (`username`/`key`) committed in a
  saved cell output of `Untitled1.ipynb` (introduced in the very first
  commit, `7ab4d1d`, so it has been public on GitHub since then). Deleted
  the notebook from HEAD — its training logic was already superseded by
  `deepfake_model.py` per the 2026-11-25 entry below, so there was nothing
  left worth keeping in it. **This does not remove the key from git
  history** — anyone can still find it in old commits/clones. The key
  must be rotated on Kaggle (Account → API → Expire API Token) regardless
  of any repo cleanup; history scrubbing (`git filter-repo` + force-push)
  is a separate, destructive step left for a deliberate decision, not done
  here.
- Fixed a real crash: `inference.predict()` assumed every uploaded image
  was already 3-channel RGB and fed it straight into
  `Normalize([0.5]*3, [0.5]*3)`. A grayscale (`L`), `RGBA`, palette (`P`),
  or `CMYK` upload — all valid things Gradio's image widget can hand back
  — produced a tensor with the wrong channel count and crashed the model's
  forward pass. `predict()` now converts non-RGB images to RGB, and raises
  a clear `ValueError`/`TypeError` for missing/non-image input instead of
  an opaque shape-mismatch error. `app.py` catches those and surfaces them
  as a `gr.Error` toast instead of a stack trace. Added parametrized tests
  for `L`/`RGBA`/`P`/`CMYK` conversion and for the rejected-input cases.
- Verified with the real test suite this time (previous entry below could
  only use `py_compile`): built a `python3.12` venv (the Homebrew
  3.11/3.14 issue described below is specific to those versions) and ran
  `pytest -v` — all 11 tests pass.

### Ideas for next time

- Rotate the leaked Kaggle key (see above) and decide whether to scrub it
  from git history.
- Add a small script to download a pretrained checkpoint (e.g. from GitHub
  Releases) so `app.py` works out of the box without manual training.
- Consider a `.gitignore`/pre-commit check (e.g. `detect-secrets` or
  `gitleaks` in CI) so a credential like this can't be committed silently
  again.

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
