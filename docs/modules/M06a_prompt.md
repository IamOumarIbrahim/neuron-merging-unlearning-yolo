Before you paste this prompt, type these two commands in the new session:

```
/model opus
/effort xhigh
```

---

# M06a: compression machinery, BN-scale pruning and quantization

You are a **child session**. You build one module, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## The project in 5 lines

1. Study: remove the effect of wrong class labels from trained YOLO detectors (unlearning), and shrink them by merging similar channels (neuron merging).
2. Data: PASCAL VOC. Models: Ultralytics YOLOv8n and YOLO11n. One RTX 4060 GPU (8 GB), which also drives the desktop and may be running a training queue while you work.
3. Three questions: how close cheap unlearning gets to retraining; whether to unlearn or merge first; whether merging brings the wrong labels back.
4. Design: `docs/STUDY_SPEC.md` (read Sections 9.4, 9.5 and 9.6 carefully). Plan and shared interfaces: `docs/PLAN.md` (Sections 3.1 and 9). Status: `docs/PROGRESS.md`.
5. Repository: `~/Code/Research/NeuronMerging`, public on GitHub as `neuron-merging-unlearning-yolo`, branch `main`.

## What already exists

- M01: pixi environment with Torch-Pruning pinned, `nmu.paths` (`ckpt_dir()`, `pretrained(name)`). Run `export PATH=$HOME/.pixi/bin:$PATH`.
- M02, M03: VOC views (`nmu.views.make_view`, views `val`, `retain_r<rate>_s<seed>`).
- M04: `nmu.train.train_module(run_id, model, data, seed, epochs, block, **overrides)` returns an FP32 module and keeps changed layer widths.
- M05: `nmu.eval.evaluate(model, flip_id, ref_model, parts, *, out_dir, batch, limit)`, `nmu.eval.efficiency(model)`, `nmu.eval.run.as_module(path)` (loads a checkpoint as FP32), `nmu.eval.run.ultra_val(model, view_id)`, `nmu.eval.run.view_image_ids(view_id)`, `nmu.eval.run.load_letterboxed(image_id)` (letterbox only, for the BatchNorm recalibration).
- M07: `nmu.unlearn` saves models as `{"model": module, "train_args": {}}` (see `nmu.unlearn.jobs.save_model`). Your `save_model` must write a file that `nmu.eval.run.as_module`, `scripts/evaluate.py` and `YOLO(path)` all load.
- M08b-1: block A jobs. Read `docs/modules/M07_report.md` and `docs/modules/M08b-1_report.md` too.
- Smoke models under `runs_dir()/smoke/`. The tiny views `smoke64` (training) and `smoke32` (validation) exist. Read the reports `docs/modules/M04_report.md` and `docs/modules/M05_report.md`.

**The run queue runs jobs from this working tree.** Block T trains until about 20:30 UTC on 10 December 2026, then block A (unlearning and evaluation) starts and runs for about 3 days. Each job starts a new process that imports the code on disk. So never edit files that running jobs use: `src/nmu/eval/`, `src/nmu/unlearn/`, `src/nmu/train.py`, `src/nmu/runlog.py`, `src/nmu/queue/`, `src/nmu/pipelines/`, `src/nmu/paths.py`, `src/nmu/flips.py`, `src/nmu/views.py`, `src/nmu/data/`, and the scripts `train.py`, `evaluate.py`, `unlearn.py`, `unlearn_tune.py`, `pipeline_eval.py`, `jobqueue.py`. Work only in `src/nmu/compress/`, `scripts/compress.py` and new test files. If you need a change elsewhere, ask the parent session first. Never change `pixi.toml` or `pixi.lock`.

## Your task

Build the structural machinery that every compression method shares, and the two baselines that need no merging maths: BN-scale channel pruning and weight quantization. A second session (M06b) adds the merging methods (Fold and NM-SiLU) on top of your machinery. Design it so M06b only has to supply a "merge plan" per channel group.

**Out of scope:** Fold, NM-SiLU, group-size designs, projection analysis (all M06b), unlearning, statistics.

## Goal, architecture, stack

**Goal:** a tested engine that takes a YOLOv8 or YOLO11 model and, for each coupled channel group, applies a merge plan (which channels join, what the kept channel's incoming weights become, how much of each removed channel's outgoing weights is added to the kept channel), then physically removes the extra channels, keeping the network valid end to end.

**Architecture:**

1. `convert.py` rewrites every C2f and C3k2 block (and C2PSA, if needed for tracing) into an exactly equivalent block without `chunk` or `split`. The first 1×1 convolution becomes two convolutions, one per half. Torch-Pruning's own YOLOv8 example does the same (its `C2f_v2`). The new classes live in `nmu.compress.modules`, so saved models unpickle.
2. `groups.py` builds a Torch-Pruning `DependencyGraph` on the converted model and lists the coupled channel groups, with protected layers excluded. Each group knows its **producers** (layers whose output channels are in the group: convolutions, depthwise convolutions and their BatchNorms) and its **consumers** (layers whose input channels are in the group), with the index map from root channels to each layer's channels.
3. `engine.py` applies a `MergePlan` to one group: write the new incoming weights of each kept channel into the producers, add the scaled outgoing weights of removed channels into the consumers, then remove the extra channels through Torch-Pruning.
4. `baselines.py`: BN-scale pruning (a plan with no compensation) and weight quantization.
5. `io.py`: save and load in a format `YOLO()` can read. `repair.py`: BatchNorm recalibration on real images. `recover.py`: the 5-epoch recovery fine-tune.

**Stack:** Torch-Pruning (pinned in M01), Ultralytics, PyTorch, numpy.

## Fixed decisions (spec Sections 9.4 to 9.6, do not change)

| Item | Rule |
|---|---|
| Protected (never merged or pruned on their output side) | The stem convolution (first layer). The final 1×1 convolution of every box and class branch in the detection head, and the DFL layer. Every layer inside C2PSA (YOLO11). |
| Width floor | A group keeps `k = max(8, ceil((1 − p) × n))` channels. A group with `n ≤ 8` is skipped. |
| Ratio | One uniform `p` for every unprotected group |
| Regions | Group region = region of its root producer. YOLOv8: backbone = model layers 0–9, neck = 10–21, head = layer 22 (Detect). YOLO11: backbone = 0–10, neck = 11–22, head = 23. |
| BN-scale pruning | Score of a channel = sum of the absolute BatchNorm scales of that channel over all producers in the group. Remove the `n − k` lowest. No compensation. |
| Quantization | Fuse BatchNorm into the convolutions first (Ultralytics `fuse()`). Then per-output-channel symmetric round-to-nearest on every convolution weight except the DFL layer: INT8 uses levels −127…127, INT4 uses −7…7, scale = max\|w\| / top level. Store dequantized FP32 weights (simulated quantization). Biases stay FP32. A quantized model is for evaluation only. |
| Repair (`repair="calib"`) | Reset every BatchNorm's running statistics, set `momentum=None` (cumulative average), run forward passes in train mode without gradients over 512 retain images (letterbox only, batch 32), then set eval mode. `repair="none"` does nothing. |
| Recovery fine-tune | `train_module` for 5 epochs on a given view: `optimizer=SGD`, `lr0=1e-3`, `lrf=0.01`, `warmup_epochs=0`, `close_mosaic=5`, `batch=16`, `nbs=16`. Ultralytics' default `nbs=64` would take only one optimiser step per 64 images (M04 report, point 3). |
| Precision | Every compressed model stays FP32. |

## Interfaces

- `nmu.compress.convert.to_split_free(model) -> nn.Module` (a deep copy, not in place)
- `nmu.compress.groups.ChannelGroup`: `gid: int`, `region: str`, `n: int`, `producers: list[(module_name, kind, index_map)]`, `consumers: list[(module_name, index_map)]`, plus the Torch-Pruning handle needed to remove channels.
- `nmu.compress.groups.build_groups(model, imgsz: int = 640) -> list[ChannelGroup]` (model must be split-free)
- `nmu.compress.engine.MergePlan` (dataclass): `keep: list[int]` (root indices of kept channels, one per cluster), `members: list[list[int]]` (the root indices merged into each kept channel, kept one first), `producer_rows: dict | None` (per producer, the new incoming weight rows, bias and BatchNorm values for each kept channel, all in BN-folded form, or `None` to leave producers as they are), `consumer_coef: list[list[float]]` (for each cluster and member, the factor that multiplies that member's outgoing weights before they are added to the kept channel's, where the kept channel's own factor is 1)
- `nmu.compress.engine.apply_plan(model, group: ChannelGroup, plan: MergePlan) -> None`
- `nmu.compress.compress(model, method: str, p: float, repair: str, calib_ids: list[str] | None = None, region: str = "all", group_design: dict | None = None, seed: int = 0) -> tuple[nn.Module, dict]`: a dispatcher. Methods registered here: `bn_prune`, `int8`, `int4`. M06b registers `fold`, `nm_silu`, `nm_vanilla` through `nmu.compress.register(name, plan_fn)`. The report dict has `method`, `p`, `repair`, `region`, `params_before`, `params_after`, `wall_s`, and one entry per group (`gid`, `region`, `n`, `k`, `skipped` with a reason).
- `nmu.compress.io.save_model(model, path: Path, report: dict | None = None) -> None` (FP32, `{"model": module, "train_args": {}, "nmu": report}`, written to a temporary file and then renamed, loadable by `YOLO(path)` and `nmu.eval.run.as_module`), `load_model(path: Path) -> nn.Module` (FP32, eval mode)
- `nmu.compress.repair.recalibrate_bn(model, image_ids: list[str], batch: int = 32) -> None`
- `nmu.compress.recover.recover(model, view: str, run_id: str, seed: int, epochs: int = 5) -> nn.Module`
- Script: `scripts/compress.py --model PATH --method M --p P --repair R [--region all] --out PATH [--seed S]`

## Review focus (failure modes no one asked about, but a user will hit)

1. A coupled group is changed in one place but not in another (a concat consumer, a residual branch, one of the four SPPF copies). The model still runs, but silently computes nonsense. The exactness test with duplicated channels catches this: it must pass for at least one group of every kind (plain, concat-consumed, residual, SPPF, head, YOLO11 depthwise).
2. Torch-Pruning cannot trace through attention (C2PSA) or through Ultralytics' `chunk`. Converting first and protecting C2PSA must make the graph build for both models.
3. A saved compressed model cannot be loaded by Ultralytics, or loads with the original widths. `YOLO(path)` must run validation with the compressed widths.
4. `p` so large that a group falls under 8 channels. The width floor applies, and the report says so.
5. Quantizing an unfused model would quantize weights that BatchNorm later rescales. Fuse first, and test that each output channel has at most 255 (INT8) or 15 (INT4) distinct weight values.

## Tasks

### Task 1: split-free conversion and groups

**Files:** create `src/nmu/compress/__init__.py`, `modules.py`, `convert.py`, `groups.py`, `tests/test_compress_groups.py`.

- [ ] Step 1: tests (`gpu` where noted):
  - `test_conversion_exact`: for YOLOv8n and YOLO11n (COCO weights from `pretrained`), the converted model's outputs equal the original's on 2 random 640 × 640 inputs, max absolute difference < 1e-5, in eval mode.
  - `test_groups_build`: groups build for both models. No group has a protected layer as a producer. Every group has `n > 0` and at least one consumer.
  - `test_group_kinds_present`: among the groups there is at least one with a concat consumer, one residual group (two or more producers), the SPPF group (a consumer whose index map has 4 copies), and a head group. For YOLO11 there is a group with a depthwise producer.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

### Task 2: the plan engine

**Files:** create `src/nmu/compress/engine.py`, `tests/test_compress_engine.py`.

- [ ] Step 1: tests:
  - `test_identity_plan`: a plan that keeps every channel (all clusters of size 1) leaves outputs unchanged (< 1e-6).
  - `test_duplicate_merge_exact` (one case per group kind listed in Task 1): make channel `j` an exact copy of channel `i` in every producer of the group (weights, bias, BatchNorm). Apply a plan that merges `j` into `i` with producers unchanged and consumer factor 1.0. The output changes by less than 1e-4, and the parameter count drops.
  - `test_shapes_kept`: after removing 30% of channels in every group (any valid plan), the detection outputs have the same shapes, the model exports to ONNX, and it runs in Ultralytics validation on the `smoke32` view.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

### Task 3: baselines, repair, io, recovery

**Files:** create `src/nmu/compress/baselines.py`, `repair.py`, `io.py`, `recover.py`, `scripts/compress.py`, `tests/test_compress_baselines.py`.

- [ ] Step 1: tests:
  - `test_bn_prune_lowest_gamma`: in a chosen group, the removed channels are exactly the lowest-score ones, and `k = max(8, ceil(0.7 n))` at `p = 0.3`.
  - `test_width_floor`: at `p = 0.98`, every merged group keeps at least 8 channels, and the report marks groups with `n ≤ 8` as skipped.
  - `test_region_only_head`: pruning with `region="head"` leaves every backbone and neck weight unchanged.
  - `test_quant_levels`: after `int8` (`int4`), every output channel of every quantized convolution has at most 255 (15) distinct values, and the DFL layer is unchanged.
  - `test_calib_changes_bn` (`gpu`): `repair="calib"` changes BatchNorm running means and leaves weights unchanged.
  - `test_save_load_roundtrip` (`gpu`): a pruned model saved with `save_model` loads with `YOLO(path)` with the same parameter count and the same `test_map` on `smoke32` (to 1e-6) as the in-memory model.
  - `test_recover_keeps_widths` (`slow`, `gpu`): `recover` for 1 epoch on the smoke view keeps the parameter count and returns FP32.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

## Acceptance tests (the parent re-runs exactly these)

From the repository root, after `export PATH=$HOME/.pixi/bin:$PATH`:

```bash
pixi run test
pixi run pytest -q -m slow tests/test_compress_groups.py tests/test_compress_engine.py tests/test_compress_baselines.py
pixi run python scripts/compress.py --model <smoke yolo11n last.pt> --method bn_prune --p 0.3 --repair calib --out <scratch folder>/m06a_check.pt
pixi run lint
git status --short          # must be empty
```

Replace `<smoke yolo11n last.pt>` with the real path of the M04 smoke run. Write that path into your report, not into a tracked file.

You are done only when every test passes. Run them all and paste the full output into your report.

## Rules

- Talk to the team lead in very simple English: short sentences, few numbers.
- Never read or touch `private/`.
- Checkpoints and caches go under the data root. Never write the data-root path into a tracked file.
- The GPU is running the queue (block T, then block A, whose SSD jobs need about 3.7 GB). Keep your GPU tests small (batch 8 or less). Never stop, pause or add to the queue yourself.
- The parent session is named "NeuronMerging parent session". You may message it with design questions.
- Work on `main`. Commit locally. **Never push.**
- No "Co-Authored-By: Claude" or "Generated with Claude" lines.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged.
- If something needs `sudo`, a login or any manual step, stop and tell the team lead exactly what to do.

## Closing step

1. Write `docs/modules/M06a_report.md`: what you built, the number of groups per model and per region, how each group kind is handled, the full output of every acceptance test, and open issues.
2. Commit it.
3. Do not message the parent session at the end. It is told automatically when you finish.
4. Tell the team lead: "M06a is done. Go back to the parent session and say done."
