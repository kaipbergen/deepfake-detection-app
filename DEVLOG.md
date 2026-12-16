# Dev Log

## 2026-12-16

- **Feature:** `inference.predict_batch()` had no limit on how many images it
  would stack into a single forward pass — the "ideas for next time" item
  from the 2026-12-12 entry below. Added a `MAX_BATCH_SIZE` constant
  (default 32, overridable via `DEEPGUARD_MAX_BATCH_SIZE` or a
  `max_batch_size` argument) and a clear `ValueError` for oversized
  batches, raised before any tensor is built. `app.py`'s `classify_batch`
  already catches `ValueError`, so the Batch tab gets this for free.
  3 new pytest cases; documented in the README.
- **Fix:** `app.py`'s `classify_batch` only caught `ValueError`/`TypeError`
  from `predict_batch`, but `Image.open(path)` on an unreadable, corrupt,
  or truncated upload raises `OSError` (`UnidentifiedImageError` is a
  subclass) — confirmed locally with both a garbage-bytes file and a
  JPEG truncated mid-file. Gradio's `file_types=["image"]` filter on the
  Batch tab is a client-side hint only, so a user could still trigger
  this and get a raw stack trace instead of a clean error toast. Now
  caught and surfaced as a `gr.Error`. Added `tests/test_app.py` (new
  file — `app.py` previously had no automated tests, only the manual
  `gradio_client` smoke test mentioned in the 2026-12-12 entry), covering
  the empty-list, unreadable-file, truncated-file, and happy-path cases.
- Verified with the real `pytest` suite and `ruff`: `python3.12` venv,
  `pip install -r requirements-dev.txt`, `ruff check .` (clean) and
  `pytest -v` — 31/31 pass (27 existing + 1 limit-rejection + 1
  exactly-at-limit + 1 custom-limit + 4 in the new `test_app.py`, net of
  the 3 existing counted once).

### Ideas for next time

- Rotate the leaked Kaggle key (still not done) and decide whether to
  scrub it from git history.
- Once a trained checkpoint exists, publish it as a GitHub Release asset
  and document the exact `--url`/`--sha256` in the README.
- `app.py`'s single-image tab (`classify`) goes through Gradio's own
  `gr.Image` component, which always hands `predict()` an already-decoded
  `PIL.Image` or `None` — so the `OSError`-from-`Image.open()` issue fixed
  today for the Batch tab can't happen there. Worth a quick grep for other
  places a raw file path reaches `Image.open()` directly if new upload
  paths are added later.

## 2026-12-12

- **Feature:** added `inference.predict_batch()`, picking up the "batch
  inference" idea from the 2026-12-06 entry below. It stacks a list of
  images into one tensor and runs a single forward pass instead of
  reloading/re-running the model per image. `predict()` is now a thin
  wrapper (`predict_batch([image])[0]`) so there's one implementation of
  the validation/RGB-conversion logic. 6 new pytest cases, including one
  asserting batch results match single-image `predict()` results exactly.
- **Feature:** added a "Batch" tab to the Gradio UI (`app.py`) alongside
  the existing single-image tab, using `predict_batch()` to classify
  multiple uploaded files in one pass and return a per-file breakdown.
  Converted `app.py` from `gr.Interface` to `gr.Blocks` to fit both tabs.
  Smoke-tested by launching the app headless and calling both endpoints
  through `gradio_client` against a live server — verified the request/
  response wiring, not prediction accuracy (no trained checkpoint here).
- **CI:** added `ruff` linting (`pyproject.toml`, wired into
  `.github/workflows/tests.yml`), since the project had tests but no
  lint. Used ruff's default rule set plus import-sort checks only —
  deliberately did not enable line-length/stylistic rules, since the
  existing code already runs a fair number of lines past typical
  defaults and a repo-wide reformat wasn't the goal. Found and fixed one
  real finding (`torch.nn as nn` → `from torch import nn` in
  `deepfake_model.py`); everything else was already clean.
- Verified all of the above with the real `pytest` suite and `ruff`: a
  `python3.12` venv, `pip install -r requirements-dev.txt`, `ruff check .`
  (clean) and `pytest -v` — 24/24 pass (19 existing + 6 new; one prior
  test file's count was double-checked against `git log`, not assumed).

### Ideas for next time

- Rotate the leaked Kaggle key (still not done) and decide whether to
  scrub it from git history.
- Once a trained checkpoint exists, publish it as a GitHub Release asset
  and document the exact `--url`/`--sha256` in the README.
- `app.py`'s Batch tab has no size/count cap on uploads — fine for manual
  use, but a script hammering it with hundreds of large images in one
  request would build one huge tensor in memory; consider a batch-size
  limit or chunking in `predict_batch`'s caller if this is ever exposed
  publicly rather than run locally.

## 2026-12-06

- **CI:** added gitleaks secret scanning (`.github/workflows/secrets-scan.yml`,
  `.gitleaks.toml`), directly motivated by the Kaggle key incident below.
  Important finding: gitleaks' *default* ruleset does **not** catch that
  leak shape (verified locally — `gitleaks detect` with defaults finds
  nothing against the actual historical commit), so a dedicated
  `kaggle-api-key` rule was added and verified against the real leaked
  commit (`7ab4d1d`). The workflow only scans newly pushed/PR'd commits
  (gitleaks-action's default range), so it won't fail CI over the
  already-known historical leak that's still sitting in git history.
- **Feature:** added `scripts/download_weights.py` so `app.py` can get a
  real checkpoint without training — downloads to a temp file, verifies an
  optional `--sha256`, and only then moves it into place, so a failed or
  corrupted download never leaves a bad file behind. No URL is hardcoded
  since no checkpoint is published yet; it requires `--url` or
  `$DEEPGUARD_WEIGHTS_URL`. 8 new pytest cases (mocked `urlopen`), plus a
  manual smoke test against a real local `http.server`.
- **Fix:** `.gitignore` didn't actually ignore `*.pth`/`*.pt` — the exact
  extension both `deepfake_model.py --output` and the new download script
  write by default — so training or downloading a checkpoint locally and
  running `git add .` would stage a multi-hundred-MB binary. Also removed
  `cat > .gitignore << 'EOL'` / trailing `EOL` lines that had been
  accidentally committed as literal file content (a leftover from however
  the file was first generated).
- Verified all of the above with the real `pytest` suite (not just
  `py_compile`): built a `python3.12` venv again, `pip install -r
  requirements-dev.txt`, `pytest -v` — 19/19 pass (11 existing + 8 new).

### Ideas for next time

- Rotate the leaked Kaggle key (still not done — see 2026-11-27 below) and
  decide whether to scrub it from git history.
- Once a checkpoint actually exists, publish it as a GitHub Release asset
  and document the exact `--url`/`--sha256` in the README instead of the
  placeholder example.
- `inference.py`/`app.py` still only handle a single image at a time —
  batch inference (a list of images in one `predict()` call) would avoid
  reloading/re-running the model per image for anyone scripting against it.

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
