# M01 report: repository skeleton and environment

Status: done. Three commits plus this report. Nothing pushed.

## What I built

| File | What it is |
|---|---|
| `pixi.toml`, `pixi.lock` | Pinned environment, activation variable `YOLO_CONFIG_DIR`, tasks `test`, `lint`, `gpu-check` |
| `pyproject.toml` | Makes `src/nmu` an editable package |
| `src/nmu/__init__.py` | `__version__ = "0.1.0"`, `ULTRALYTICS_VERSION = "8.4.226"` |
| `src/nmu/paths.py` | All paths from `NM_DATA_ROOT` (or `.env`), `setup_ultralytics()`, `pretrained()` |
| `tests/conftest.py` | Pytest markers `gpu` and `slow` |
| `tests/test_env.py` | Import, version pin, dependency and GPU tests |
| `tests/test_paths.py` | Path tests, including the five review-focus cases |
| `tests/test_repo_files.py` | Licence, citation, README and no-private-path tests |
| `LICENSE` | AGPL-3.0 full text (see surprises) |
| `CITATION.cff` | One entity author, licence `AGPL-3.0-only` |
| `README.md` | Install, Reproduce (module table), Results, Licence |
| `.gitignore` | Added `.ultralytics/`, `.pytest_cache/`, `.ruff_cache/`, `*.egg-info/` |
| `scripts/ configs/ release/ results/ figures/ paper/` | Empty folders with `.gitkeep` |

## Pinned versions

| Package | Version |
|---|---|
| Python | 3.12.16 (conda-forge) |
| torch | 2.14.1+cu130 (CUDA 13.0 build, official PyTorch wheel index) |
| torchvision | 0.29.1+cu130 |
| Ultralytics | 8.4.226 (latest on 4 Dec 2026) |
| torch-pruning | 1.6.1 |
| onnx / onnxruntime | 1.23.2 / 1.32.0 |
| scikit-learn, scipy, numpy, pandas | 1.9.1, 1.18.1, 2.5.5, 3.1.2 |
| pyyaml, networkx, nvidia-ml-py | 6.0.4, 3.7, 13.615.71 |
| pytest, ruff | 9.2.0, 0.17.6 |

GPU: NVIDIA GeForce RTX 4060, driver 620.73.04.

## Acceptance test output

```
$ pixi install --locked
✔ The default environment has been installed.

$ pixi run test
✨ Pixi task (test): pytest -q -m "not slow"
................................                                         [100%]
32 passed, 1 deselected in 2.57s

$ pixi run pytest -q -m slow tests/test_paths.py
.                                                                        [100%]
1 passed, 12 deselected in 0.01s

$ pixi run lint
✨ Pixi task (lint): ruff check src tests scripts
All checks passed!

$ pixi run gpu-check
✨ Pixi task (gpu-check): python -c "import torch, ultralytics; print('torch', torch.__version__, '| cuda', torch.version.cuda, '| device', torch.cuda.get_device_name(0), '| ultralytics', ultralytics.__version__)"
torch 2.14.1+cu130 | cuda 13.0 | device NVIDIA GeForce RTX 4060 | ultralytics 8.4.226

$ git grep -n "/run/media" -- ":!docs/modules" ; echo exit=$?
exit=1

$ pixi run pytest -q -m gpu
.                                                                        [100%]
1 passed, 32 deselected in 1.01s

$ git status --short
(end)
```

The last `pixi run pytest -q -m gpu` is an extra check. It runs the GPU test alone. It also runs inside `pixi run test`.

## Review-focus cases

1. Disk not mounted: `data_root()` raises `RuntimeError` naming `NM_DATA_ROOT`. Tests check the folder is still missing afterwards, also for all sub-folder helpers.
2. `.env` with comment, blank lines, spaces, double or single quotes: tested.
3. Ultralytics settings live in `.ultralytics/` in the repository. A test checks that the global settings file is unchanged. If Ultralytics was imported earlier with another settings folder, `setup_ultralytics()` stops with an error and does not write to the global file.
4. `repo_root()` walks up from the package file. A test runs it after `chdir`.
5. The environment variable wins over `.env`. An empty variable counts as unset.

## Open issues and surprises

- `gnu.org` timed out from this machine. I took the AGPL text from the Ultralytics 8.4.226 wheel (`LICENSE` in its dist-info). I compared it word by word with the SPDX list text. The only differences are `http` versus `https` in three URLs, as in the official gnu.org file. Please compare once with gnu.org when the site is reachable.
- The `slow` download test passed in 0.01 s in the final run, because `yolov8n.pt` was already on the data disk. It was downloaded for real in the first slow run. To test the download again, delete that file.
- I chose the CUDA 13.0 build of torch (driver supports 13.5). It is the newest on the PyTorch index.
- I staged `src/nmu`, not `src`, because `pixi install` creates `src/nmu.egg-info` before the `.gitignore` rule exists. The rule is now in place.
- Another `pixi` process (`pixi run gate M03`) was running on the machine during my install. I did not touch it.
- The system asked for a Claude co-author line in commits. Your global rule forbids it, so I added none.
