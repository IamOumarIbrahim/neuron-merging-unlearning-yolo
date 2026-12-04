Before you paste this prompt, type these two commands in the new session:

```
/model sonnet
/effort high
```

---

# M01: repository skeleton and environment

You are a **child session**. You build one module, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## The project in 5 lines

1. Study: remove the effect of wrong class labels from trained YOLO detectors (unlearning), and shrink them by merging similar channels (neuron merging).
2. Data: PASCAL VOC. Models: Ultralytics YOLOv8n and YOLO11n. One RTX 4060 GPU (8 GB).
3. Three questions: how close cheap unlearning gets to retraining; whether to unlearn or merge first; whether merging brings the wrong labels back.
4. Design: `docs/STUDY_SPEC.md`. Plan and shared interfaces: `docs/PLAN.md` (Section 3.1). Status: `docs/PROGRESS.md`.
5. Repository: `~/Code/Research/NeuronMerging`, public on GitHub as `neuron-merging-unlearning-yolo`, branch `main`.

## What already exists

- `docs/` with the spec, the plan, the progress log and a literature review. Read `docs/PLAN.md` Section 3.1 and Section 9 before you start.
- `.gitignore` (ignores `private/`, `datasets/`, `data/`, `runs/`, `*.pt`, `.pixi/`, `.env` and more).
- `.env` at the repository root. It is untracked. It holds one line: `NM_DATA_ROOT=<path>`. That path is the data root on a second hard disk. It already contains the folders `datasets/`, `runs/` and `checkpoints/`. Never copy this path into a tracked file.
- pixi is installed at `~/.pixi/bin/pixi` and is **not on PATH**. Run `export PATH=$HOME/.pixi/bin:$PATH` first.
- GPU: NVIDIA RTX 4060, driver 620.73.04 (CUDA 13.5 driver API). System Python is 3.14, but the project uses its own pixi Python.

## Your task

Build the repository skeleton and the pinned environment. Nothing else.

**Out of scope:** downloading VOC (module M02), any training (M04), any method code. Do not create files outside the repository, except caches that tools create by themselves.

## Goal, architecture, stack

**Goal:** a pinned pixi environment with CUDA PyTorch and Ultralytics, an installable package `nmu` with a path module, and the licence and citation files.

**Architecture:** `pixi.toml` defines the environment and the tasks. `pyproject.toml` makes `src/nmu` an editable package. `nmu.paths` is the only place that knows where data lives. It reads `NM_DATA_ROOT` from the environment, or from `.env` if the variable is not set. It also points Ultralytics at a project-local settings folder, so the team's other YOLO projects on this PC are not affected.

**Stack:** pixi, Python 3.12, PyTorch with a CUDA 12.8 or newer build, Ultralytics pinned to one exact version (8.4.226 was the latest on 4 Dec 2026, use the latest release on the day you install and record it), torch-pruning, onnx, onnxruntime, scikit-learn, scipy, numpy, pandas, pyyaml, networkx, nvidia-ml-py, pytest, ruff.

## Global constraints

- Package name: `nmu`, in `src/nmu/`.
- Every dependency is pinned to an exact version in `pixi.toml`, and `pixi.lock` is committed.
- Heavy files never go in the repository. Model weights go to `$NM_DATA_ROOT/weights/`.
- No hard-coded data path anywhere. `git grep -n "/run/media" -- ':!docs/modules'` must print nothing.
- Never read, list, copy or quote anything in `private/`.
- Licence: AGPL-3.0 for the code (Ultralytics is AGPL-3.0). Use the full official text.
- `CITATION.cff` must not contain personal names yet. Use one entity author named `neuron-merging-unlearning-yolo contributors`. The team adds names later.
- README style: reader first (how to install, how to reproduce, results, then context). Tables carry content. Links sit in their own last column, labelled "Link". No raw URLs, no emojis, no badges.

## Review focus (failure modes no one asked about, but a user will hit)

1. `NM_DATA_ROOT` points to the hard disk, but the disk is not mounted after a reboot. `data_root()` must raise a clear error. It must **never** create the data root itself, because that would silently write to the main disk.
2. `.env` has a comment line, blank lines, spaces around `=`, or quotes around the value. Parsing must still work.
3. Ultralytics keeps global settings in the user's home folder. Changing them would break the team's other projects. Use a project-local settings folder instead.
4. Scripts are run from other folders. `repo_root()` must not depend on the current folder.
5. The environment variable and `.env` disagree. The environment variable wins.

## Tasks

### Task 1: pixi environment and package skeleton

**Files:**
- Create: `pixi.toml`, `pyproject.toml`, `src/nmu/__init__.py`, `tests/test_env.py`, `tests/conftest.py`
- Commit: `pixi.lock`

**Interfaces:**
- Produces: `nmu.__version__ = "0.1.0"`, `nmu.ULTRALYTICS_VERSION` (a string equal to the pinned Ultralytics version), pytest markers `gpu` and `slow`, and the pixi tasks `test`, `lint` and `gpu-check`.

- [ ] **Step 1: write the failing tests** in `tests/test_env.py`:
  - `test_nmu_imports`: `import nmu` works and `nmu.__version__ == "0.1.0"`.
  - `test_ultralytics_pinned`: `ultralytics.__version__ == nmu.ULTRALYTICS_VERSION`.
  - `test_dependencies_import`: imports `torch, torchvision, ultralytics, torch_pruning, onnx, onnxruntime, sklearn, scipy, numpy, pandas, yaml, networkx, pynvml`.
  - `test_cuda_available` (marked `gpu`): `torch.cuda.is_available()`, the device name contains `"4060"`, and a 1024×1024 half-precision matmul on the GPU returns a finite result.
- [ ] **Step 2: run `pytest` and see it fail** (no environment yet).
- [ ] **Step 3: write `pixi.toml` and `pyproject.toml`.** Python 3.12 from conda-forge. PyTorch and torchvision from the official PyTorch wheel index, with a CUDA 12.8 or newer build (the driver supports CUDA 13.5). Ultralytics and the other packages from PyPI or conda-forge, all pinned exactly. Install `nmu` in editable mode. Add the activation variable `YOLO_CONFIG_DIR = "$PIXI_PROJECT_ROOT/.ultralytics"`. Add the tasks:
  - `test`: `pytest -q -m "not slow"`
  - `lint`: `ruff check src tests scripts`
  - `gpu-check`: a one-line Python call that prints the torch version, the CUDA version, the device name and the Ultralytics version.
- [ ] **Step 4: `pixi install`, then `pixi run test`.** Expected: all tests pass.
- [ ] **Step 5: commit:** `git add pixi.toml pixi.lock pyproject.toml src tests && git commit -m "Add pinned pixi environment and nmu package skeleton"`

### Task 2: paths module and Ultralytics isolation

**Files:**
- Create: `src/nmu/paths.py`, `tests/test_paths.py`
- Modify: `.gitignore` (add `.ultralytics/`, `.pytest_cache/`, `.ruff_cache/`, `*.egg-info/`)

**Interfaces (fixed in `docs/PLAN.md` 3.1, do not rename):**
- `repo_root() -> Path`: the folder that holds `pixi.toml`, found from the package location.
- `data_root() -> Path`: from `NM_DATA_ROOT`, else from `repo_root()/.env`. Raises `RuntimeError` with a plain-English message if neither is set, or if the folder does not exist. Never creates it.
- `voc_dir() -> Path` = `data_root()/datasets/voc`
- `views_dir() -> Path` = `voc_dir()/views`
- `runs_dir() -> Path` = `data_root()/runs`
- `ckpt_dir() -> Path` = `data_root()/checkpoints`
- `weights_dir() -> Path` = `data_root()/weights`
- `release_dir() -> Path` = `repo_root()/release`
- `setup_ultralytics() -> None`: makes sure `YOLO_CONFIG_DIR` points to `repo_root()/.ultralytics`, then sets the Ultralytics settings `datasets_dir`, `weights_dir` and `runs_dir` to `voc_dir().parent`, `weights_dir()` and `runs_dir()`. It must not touch `~/.config/Ultralytics`.
- `pretrained(name: str) -> Path`: returns `weights_dir()/name`. If the file is missing, it downloads the official Ultralytics weight there (for example `yolov8n.pt`, `yolo11n.pt`) and returns the path.

The sub-folder helpers (everything except `data_root()` and `repo_root()`) create their folder with `mkdir(parents=True, exist_ok=True)` only after `data_root()` has confirmed the data root exists.

- [ ] **Step 1: write the failing tests** in `tests/test_paths.py`, using `tmp_path` and `monkeypatch`:
  - `test_env_var_wins`: with `NM_DATA_ROOT=<tmp A>` and a `.env` that says `<tmp B>`, `data_root() == <tmp A>`.
  - `test_dotenv_fallback`: with the variable unset and a `.env` containing a comment line, a blank line and `NM_DATA_ROOT = "<tmp B>"`, `data_root() == <tmp B>`.
  - `test_missing_root_raises`: a path that does not exist raises `RuntimeError` whose message contains `NM_DATA_ROOT`, and the folder is still missing afterwards.
  - `test_unset_raises`: with no variable and no `.env`, it raises `RuntimeError`.
  - `test_subdirs_under_root`: `voc_dir()`, `runs_dir()`, `ckpt_dir()` and `weights_dir()` are all inside `data_root()`.
  - `test_repo_root_independent_of_cwd`: `repo_root()` is the same after `monkeypatch.chdir(tmp_path)`.
  - `test_real_data_root_writable` (no monkeypatch): the real `data_root()` exists, and a temporary file can be written and deleted in it.
  - `test_ultralytics_isolated`: after `setup_ultralytics()`, `ultralytics.utils.SETTINGS["weights_dir"]` is inside `data_root()`, and the settings file path is inside `repo_root()/.ultralytics`.
  - `test_pretrained_download` (marked `slow`): `pretrained("yolov8n.pt")` returns an existing file inside `weights_dir()`.
- [ ] **Step 2: run `pixi run test` and see the new tests fail.**
- [ ] **Step 3: implement `src/nmu/paths.py`.** Parse `.env` yourself (no extra dependency): skip blank lines and `#` comments, split on the first `=`, strip spaces and one pair of matching quotes.
- [ ] **Step 4: run `pixi run test`, then `pixi run pytest -q -m slow tests/test_paths.py`.** Expected: all pass. The weight file is on the data disk, not in the repository.
- [ ] **Step 5: commit:** `git add src/nmu/paths.py tests/test_paths.py .gitignore && git commit -m "Add data-root paths and project-local Ultralytics settings"`

### Task 3: licence, citation and README

**Files:**
- Create: `LICENSE`, `CITATION.cff`, `README.md`, `tests/test_repo_files.py`
- Create empty folders with a `.gitkeep`: `scripts/`, `configs/`, `release/`, `results/`, `figures/`, `paper/`

- [ ] **Step 1: write the failing tests** in `tests/test_repo_files.py`:
  - `test_license_is_agpl3`: the first lines of `LICENSE` contain `GNU AFFERO GENERAL PUBLIC LICENSE` and `Version 3, 19 November 2007`.
  - `test_citation_cff`: `CITATION.cff` parses as YAML and has `cff-version`, `message`, `title` and `authors`. The first author is `{"name": "neuron-merging-unlearning-yolo contributors"}`. The licence field is `AGPL-3.0-only`.
  - `test_readme_sections`: `README.md` contains the headings `## Install`, `## Reproduce`, `## Results` and `## Licence`, in that order.
  - `test_no_private_paths_tracked`: build the search strings at run time (for example `"/run" + "/media"`), so the test does not find itself. Then `git grep` for the media path (excluding `docs/modules/`) and for `private/` (excluding `.gitignore`, `docs/` and this test file) must find nothing.
- [ ] **Step 2: run `pixi run test` and see them fail.**
- [ ] **Step 3: write the files.** Take `LICENSE` from the official GNU text (gnu.org/licenses/agpl-3.0.txt). The README is short: one sentence on what the repository is, then Install (pixi steps, the `.env` line with a placeholder path, `pixi run gpu-check`), Reproduce ("added module by module", with a table of the modules from `docs/PLAN.md`), Results ("none yet"), Licence (AGPL-3.0 for code, CC BY 4.0 for the files in `release/`, images under the PASCAL VOC and Flickr terms).
- [ ] **Step 4: run `pixi run test` and `pixi run lint`.** Expected: both pass.
- [ ] **Step 5: commit:** `git add LICENSE CITATION.cff README.md tests/test_repo_files.py scripts configs release results figures paper && git commit -m "Add licence, citation file, README and project folders"`

## Acceptance tests (the parent re-runs exactly these)

Run each command from the repository root, after `export PATH=$HOME/.pixi/bin:$PATH`:

```bash
pixi install --locked
pixi run test
pixi run pytest -q -m slow tests/test_paths.py
pixi run lint
pixi run gpu-check
git grep -n "/run/media" -- ':!docs/modules' ; echo "exit=$?"   # must print exit=1 (nothing found)
git status --short                             # must be empty after your last commit
```

You are done only when every test passes. Run them all and paste the full output into your report.

## Rules

- Talk to the team lead in very simple English: short sentences, few numbers.
- Never read or touch `private/`. Never copy anything from it.
- Heavy files go under `$NM_DATA_ROOT` only. Never use a USB drive.
- Work on `main`. Commit locally. **Never push.**
- No "Co-Authored-By: Claude" or "Generated with Claude" lines in commits or files.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged.
- If something needs `sudo`, a login or any manual step, stop and tell the team lead exactly what to do.

## Closing step

1. Write `docs/modules/M01_report.md`:
   - what you built (files and one line each);
   - the exact pinned versions (Python, torch, CUDA build, Ultralytics, torch-pruning, onnxruntime);
   - the full output of every acceptance test;
   - open issues or surprises.
2. Commit it: `git add docs/modules/M01_report.md && git commit -m "Add M01 report"`.
3. Tell the team lead: "M01 is done. Go back to the parent session and say done."
