Before you paste this prompt, type these two commands in the new session:

```
/model sonnet
/effort high
```

---

# M04: training wrapper, run logging and speed test

You are a **child session**. You build one module, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## The project in 5 lines

1. Study: remove the effect of wrong class labels from trained YOLO detectors (unlearning), and shrink them by merging similar channels (neuron merging).
2. Data: PASCAL VOC. Models: Ultralytics YOLOv8n and YOLO11n. One RTX 4060 GPU (8 GB), which also drives the desktop.
3. Three questions: how close cheap unlearning gets to retraining; whether to unlearn or merge first; whether merging brings the wrong labels back.
4. Design: `docs/STUDY_SPEC.md` (read Sections 9.1, 9.2 and 11). Plan and shared interfaces: `docs/PLAN.md` (Sections 3.1, 7 and 9). Status: `docs/PROGRESS.md`.
5. Repository: `~/Code/Research/NeuronMerging`, public on GitHub as `neuron-merging-unlearning-yolo`, branch `main`.

## What already exists

- M01: pinned pixi environment, package `nmu`. Run `export PATH=$HOME/.pixi/bin:$PATH`. `nmu.paths`: `runs_dir()`, `ckpt_dir()`, `weights_dir()`, `pretrained(name)`, `setup_ultralytics()` (call it before any Ultralytics use).
- M02: VOC views. `nmu.views.make_view(view_id, image_ids, labels=None, val_view="val") -> Path` returns an Ultralytics dataset YAML. Base views `clean`, `val`, `test` exist. `nmu.data.voc.split_ids(name)`.
- M03: bad-label sets and their views (for example `uniform_r10_s0`, `retain_r10_s0`), and `nmu.views.ensure_view` (keeps a view that is already right, so a running training is not disturbed). Read `docs/modules/M02_report.md` and `docs/modules/M03_report.md`.
- Build the smoke views with `make_view`: first `smoke32` (32 validation images, `val_view="smoke32"`), then `smoke64` (64 training images, `val_view="smoke32"`), because a view's `val_view` must exist first.

## Your task

Build the training wrapper that every later module and the run queue use: the shared recipe, resume after a crash, a complete log of each run (GPU energy included), training of an in-memory model object, a smoke test and a speed test.

**Out of scope:** the full training runs (the parent starts them through the queue, module M08), metrics beyond what Ultralytics reports, unlearning and merging.

## Goal, architecture, stack

**Goal:** `train()` turns (model name, view, seed, epochs) into a finished, logged, resumable Ultralytics run folder on the data disk. `train_module()` does the same for a model object whose layers were changed (merged), without letting Ultralytics rebuild it.

**Architecture:** `configs/recipe.yaml` holds the shared recipe. `nmu.train` reads it, merges overrides, and calls Ultralytics. `nmu.runlog.RunLog` wraps every run and writes `run_log.json`. A run folder is finished when it has a `DONE` file.

**Stack:** Ultralytics (pinned in M01), PyTorch, nvidia-ml-py (`pynvml`), PyYAML.

## Fixed decisions (from the spec, do not change)

`configs/recipe.yaml` must hold exactly these values:

| Key | Value | Note |
|---|---|---|
| `epochs` | 100 | The parent may switch to 50 by the epoch rule (spec 9.1) |
| `imgsz` | 640 | |
| `batch` | 16 | |
| `workers` | 8 | The CPU has 6 cores and 12 threads |
| `optimizer` | `SGD` | Fixed on purpose. Ultralytics `auto` would choose AdamW for short runs, so later fine-tunes would silently change optimiser. |
| `lr0` | 0.01 | |
| `lrf` | 0.01 | |
| `momentum` | 0.937 | |
| `weight_decay` | 0.0005 | |
| `warmup_epochs` | 3.0 | |
| `close_mosaic` | 10 | |
| `amp` | true | |
| `deterministic` | true | |
| `cache` | false | The speed test reports whether `ram` or `disk` is better. The parent decides. |
| `plots` | false | Saves time and disk |
| `val` | true | Validation on the `val` view each epoch, for monitoring only |

Other rules:

- Every experiment uses `last.pt`. Never `best.pt`.
- Run folder: `runs_dir()/<block>/<run_id>/` (Ultralytics `project=runs_dir()/<block>`, `name=<run_id>`, `exist_ok=True`).
- Pretrained start: `nmu.paths.pretrained("<model>.pt")`, where model is `yolov8n` or `yolo11n` (later maybe `yolov8s`, `yolo11s`).

## Interfaces (fixed in `docs/PLAN.md` 3.1)

- `nmu.train.load_recipe(path: Path | None = None) -> dict`
- `nmu.train.train(run_id: str, model: str, data: Path, seed: int, epochs: int, block: str = "T", **overrides) -> Path`
  - If `<run dir>/DONE` exists: return at once, train nothing.
  - Else if `<run dir>/weights/last.pt` exists: resume (`YOLO(last.pt).train(resume=True)`).
  - Else: start from `pretrained(model + ".pt")` with the recipe, `seed`, `epochs`, `data`, and the overrides.
  - On success: write `metrics.json` (the last row of `results.csv` as numbers), then `DONE`, inside `RunLog`. Return the run folder.
- `nmu.train.train_module(run_id: str, model: torch.nn.Module, data: Path, seed: int, epochs: int, block: str, **overrides) -> torch.nn.Module`
  - Trains the given module itself. The stock Ultralytics trainer rebuilds the model from its YAML, which would undo merged layer widths. Subclass the Ultralytics `DetectionTrainer` so the trainer uses this exact module.
  - Same run folder, `RunLog`, `metrics.json` and `DONE` rules. A short job that crashes restarts from the beginning (no resume needed).
  - Returns the trained module in **full precision (FP32)**: take the trainer's in-memory EMA model, not `last.pt`. Ultralytics saves `last.pt` in half precision (FP16), and FP16 would erase the small weight changes that unlearning makes. Also save it as `weights/last_fp32.pt` (a dictionary with key `model`, loadable by `YOLO()`).
- `nmu.runlog.RunLog(run_dir: Path, config: dict)`: context manager. Writes `run_log.json` with: `run_id`, `config` (all arguments after merging), `seed`, `git_commit`, `git_dirty` (true if tracked files differ from the commit), `gpu_name`, `driver_version`, `cuda_version`, `torch_version`, `ultralytics_version`, `nmu_version`, `python_version`, `segments` (one per start: `start`, `end`, `wall_s`, `energy_kwh`, `status`), `wall_s_total`, `energy_kwh_total`, `transfer` (the "Transferred X/Y items" numbers from the Ultralytics log, when present). A resumed run appends a segment. Never store the host name or any personal path.
- `nmu.runlog.gpu_energy_counter() -> float | None`: total GPU energy in kWh from NVML (`nvmlDeviceGetTotalEnergyConsumption`, in millijoules), or `None` if unsupported. If it is unsupported, `RunLog` samples power once per second in a thread and integrates it.

Scripts:

- `scripts/train.py --run-id ID --model NAME --data YAML --seed S --epochs E [--block T] [--key value ...]`
- `scripts/train.py --smoke`: builds views `smoke64` (64 training images, clean labels, `val_view="smoke32"`) and `smoke32` (32 validation images), then trains `yolov8n` and `yolo11n` for 2 epochs each in block `smoke`.
- `scripts/throughput.py --model yolov8n --data <clean view YAML> --epochs 3 [--cache false|ram|disk] [--batch 16]`: a timed training on the full training view in block `throughput`. It writes `results/throughput.csv` (model, cache, batch, epoch, seconds, images per second, peak GPU memory) for epochs 2 and 3 only, the steady state. The parent runs it on the full data, not you.

## Review focus (failure modes no one asked about, but a user will hit)

1. A run that already finished is started again by the queue after a reboot. It must be skipped, not retrained, and Ultralytics must not raise "nothing to resume".
2. The PC reboots in the middle of an epoch. The next call resumes from `last.pt` and loses at most one epoch. Wall time and energy add up over segments.
3. A merged model trained through the stock Ultralytics trainer quietly gets its original widths back. `train_module` must keep the parameter count.
4. Ultralytics writes files into the current folder (weights, AMP test downloads, run folders). Nothing may appear in the repository after training.
5. NVML energy is not available, or the counter wraps. The log must then use power sampling, not crash, and not write a negative energy.

## Tasks

### Task 1: recipe and run log

**Files:** create `configs/recipe.yaml`, `src/nmu/runlog.py`, `tests/test_runlog.py`.

- [ ] Step 1: tests:
  - `test_recipe_values`: `load_recipe()` returns the table above exactly.
  - `test_runlog_fields`: a `RunLog` around a 1-second dummy job writes every field above, `git_commit` equals `git rev-parse HEAD`, and `wall_s_total` is between 0.9 and 5.
  - `test_runlog_segments`: two `RunLog` uses on the same folder give two segments and sum their wall times.
  - `test_energy_positive` (marked `gpu`): 5 seconds of GPU matmuls inside `RunLog` give `energy_kwh_total > 0`.
  - `test_energy_fallback`: with `gpu_energy_counter` monkeypatched to return `None`, the sampling fallback runs and the energy is not negative.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

### Task 2: train and resume

**Files:** create `src/nmu/train.py`, `scripts/train.py`, `tests/test_train.py`.

- [ ] Step 1: tests (marked `slow` and `gpu`, using the smoke views at `imgsz=320`):
  - `test_smoke_train`: a 2-epoch `yolov8n` run produces `weights/last.pt`, `results.csv` with 2 rows, `metrics.json`, `DONE`, and a complete `run_log.json`.
  - `test_skip_done`: calling `train()` again on that run returns in under 5 seconds and does not change `last.pt`.
  - `test_resume_after_kill`: start a 3-epoch run in a subprocess. Kill it (SIGKILL) as soon as `results.csv` has 1 row. Call `train()` again. It finishes with 3 rows in `results.csv`, and `run_log.json` has 2 segments.
  - `test_nothing_in_repo`: after these runs, `git status --porcelain` shows no new file in the repository.
  - `test_yolo11n_smoke`: the same 2-epoch run works for `yolo11n`.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement `train()` and the CLI.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

### Task 3: train an in-memory module, and the speed test

**Files:** extend `src/nmu/train.py`. Create `scripts/throughput.py`, `tests/test_train_module.py`.

- [ ] Step 1: tests (marked `slow` and `gpu`):
  - `test_module_keeps_architecture`: load the smoke `yolov8n` `last.pt`. Change its width: replace one hidden convolution of the detection head's box branch by one with 8 fewer output channels, and cut the next layer's input to match (a crude stand-in for merging). Train it with `train_module` for 1 epoch. The parameter count after training equals the count before, at least one weight changed, the returned module is FP32, and `weights/last_fp32.pt` loads with `YOLO()` with the same parameter count.
  - `test_module_run_logged`: that run has `DONE`, `metrics.json` and `run_log.json`.
  - `test_throughput_script`: `scripts/throughput.py` on the smoke view for 3 epochs writes rows for epochs 2 and 3 with positive images per second (write to a temporary CSV in the test).
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement `train_module` (a `DetectionTrainer` subclass whose `get_model` returns the given module) and the speed script.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

## Acceptance tests (the parent re-runs exactly these)

From the repository root, after `export PATH=$HOME/.pixi/bin:$PATH`:

```bash
pixi run test
pixi run pytest -q -m slow tests/test_runlog.py tests/test_train.py tests/test_train_module.py
pixi run python scripts/train.py --smoke
pixi run lint
git status --short          # must be empty
```

You are done only when every test passes. Run them all and paste the full output into your report.

## Rules

- Talk to the team lead in very simple English: short sentences, few numbers.
- Never read or touch `private/`.
- Runs, weights and caches go under the data root only. Never write the data-root path into a tracked file.
- Keep GPU jobs small (smoke views, `imgsz=320`, a few epochs). The GPU also drives the desktop.
- Work on `main`. Commit locally. **Never push.**
- No "Co-Authored-By: Claude" or "Generated with Claude" lines.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged.
- If something needs `sudo`, a login or any manual step, stop and tell the team lead exactly what to do.

## Closing step

1. Write `docs/modules/M04_report.md`: what you built, how resume and `train_module` work, the smoke-run times, the full output of every acceptance test, and open issues.
2. Commit it.
3. Tell the team lead: "M04 is done. Go back to the parent session and say done."
