Before you paste this prompt, type these two commands in the new session:

```
/model opus
/effort xhigh
```

---

# M07: unlearning methods for YOLO

You are a **child session**. You build one module, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## The project in 5 lines

1. Study: remove the effect of wrong class labels from trained YOLO detectors (unlearning), and shrink them by merging similar channels (neuron merging).
2. Data: PASCAL VOC. Models: Ultralytics YOLOv8n and YOLO11n. One RTX 4060 GPU (8 GB), which also drives the desktop and may be running a training queue while you work.
3. Three questions: how close cheap unlearning gets to retraining; whether to unlearn or merge first; whether merging brings the wrong labels back.
4. Design: `docs/STUDY_SPEC.md` (read Sections 0, 7.2, 9.3 and 11 carefully). Plan and shared interfaces: `docs/PLAN.md` (Sections 3.1 and 9). Status: `docs/PROGRESS.md`.
5. Repository: `~/Code/Research/NeuronMerging`, public on GitHub as `neuron-merging-unlearning-yolo`, branch `main`.

## What already exists

- M01: pixi environment, `nmu.paths` (`ckpt_dir()`, `views_dir()`). Run `export PATH=$HOME/.pixi/bin:$PATH`.
- M02: `nmu.data.voc`, `nmu.views.make_view`.
- M03: `nmu.flips.load_flipset(flip_id)` (forget IDs and bad labels), `retain_ids(rate, seed)`. Views `<flip_id>`, `retain_r<rate>_s<seed>`, `forget_bad_<flip_id>`.
- M04: `nmu.train.train_module(...)` returns an FP32 module, `nmu.runlog.RunLog` (wall time and GPU energy).
- M05 (`src/nmu/eval/`, read it before you start, reuse it, do not copy it):
  - `nmu.eval.evaluate(model, flip_id, ref_model, parts, *, out_dir=None, batch=32, limit=None)`. `model` is a `.pt` path or an `nn.Module`. With `out_dir`, it also writes `test_stats.npz` and `boxes.npz` there. `limit=N` uses only the first N images of every view (for tests only, never for results).
  - `nmu.eval.run.as_module(path)` loads a checkpoint as an FP32 module (Ultralytics `load_checkpoint`). `run.working_copy(model)` gives a frozen eval-mode copy. `run.deterministic()` makes GPU numbers repeatable.
  - `nmu.eval.run.raw_predictions(model, image_ids, batch)`: raw boxes and the 20 class scores per anchor, in letterboxed pixels. `run.image_letterbox(image_id)` and `run.gt_to_letterbox(xywhn, lb)` map ground-truth boxes into that frame. `nmu.eval.core.match_boxes` matches them.
  - `nmu.eval.run.view_image_ids(view_id)`, `run.view_labels(view_id, image_id)`, `run.ultra_val(model, view_id)` (Ultralytics validation, returns `map`, `map50`).
  - `nmu.eval.run._batch_losses(criterion, preds, targets)` shows how to call the Ultralytics 8.4.226 `v8DetectionLoss` pieces (assigner, `bbox_decode`, BCE, CIoU, DFL) and get the anchor assignment (`fg_mask`, `target_scores`). Your `DetLoss` should follow the same pattern. Ultralytics is pinned at 8.4.226.
- Smoke models from M04 under `runs_dir()/smoke/`. Read the reports `docs/modules/M02_report.md` to `docs/modules/M05_report.md`.
- Timing: block T (the training queue) ends around 20:30 UTC on 10 December 2026. Block A (your methods on 40 models) is meant to start right after it. Work steadily, but never skip a test to save time.

## Your task

Implement the four core unlearning methods of spec Section 9.3 for Ultralytics YOLOv8 and YOLO11 (FT, NegGrad+, SCRUB, SSD), with timing, the tuning protocol, and a command-line script.

**Out of scope:** optional methods (SalUn, Bad Teacher), merging, statistics, running the full experiments (the parent queues them).

## Goal, architecture, stack

**Goal:** `unlearn(model, method, flip_id, hparams, seed)` returns an edited FP32 model and a timing record. The forgetting acts only on the class outputs of anchors matched to forget boxes, because the boxes themselves are correct.

**Architecture:** a loss helper wraps the Ultralytics detection loss and exposes the anchor assignment (which anchors are positive, and which class each one is assigned). FT reuses `train_module`. NegGrad+ and SCRUB use one shared custom loop over a retain loader and a forget loader. SSD needs no training loop, only two Fisher passes. Each method lives in its own file.

**Stack:** Ultralytics (pinned), PyTorch, numpy.

## Fixed decisions (spec Section 9.3, do not change)

Shared rules:

- What the methods know: the forget image IDs and their bad labels. Never the true labels.
- Boxes in forget images are correct. No method ever pushes box or DFL outputs away from forget boxes. Box and DFL losses on forget images are ordinary losses.
- Background anchors of forget images have correct targets (no object). Treat them like retain data.
- "Positive anchors" are those the Ultralytics task-aligned assigner matches to forget boxes (using the bad labels as targets). Forgetting acts on the class outputs of these anchors only.
- Data: retain loader over view `retain_r<rate>_s<seed>`, forget loader over the forget images with bad labels. Ultralytics training augmentation with `mosaic=0` and `mixup=0`, `imgsz=640`, `batch=16`, shuffled with the given seed. A forget batch is drawn alongside each retain batch, cycling through the forget set.
- Optimiser for the custom loops: SGD, momentum 0.937, weight decay 5e-4, no warm-up, learning rate decayed linearly to 1% of its start over the run, gradient-norm clip 10.
- Output: an FP32 module (never `.half()`), saved as `{"model": module, "train_args": {}}` with `torch.save`, written to a temporary file and then renamed (`nmu.compress` does not exist yet). This is the format `nmu.eval.run.as_module`, `scripts/evaluate.py` and `YOLO(path)` load. File: `ckpt_dir()/A/<run_id>/model.pt`, with `run_log.json` and `metrics.json` next to it.

| Method | What it does | Grid (index c0 to c3) |
|---|---|---|
| `ft` | `train_module` on the retain view. Overrides: `optimizer=SGD`, `lr0` from the grid, `lrf=0.01`, `warmup_epochs=0`, `close_mosaic=epochs` (no mosaic), `batch=16`, `nbs=16` (the default `nbs=64` takes one step per 64 images, M04 report point 3). Pass a copy of the model: `train_module` trains in place. | epochs {5, 10} × lr0 {1e-3, 1e-4} |
| `neggrad_plus` | Per step: `α · L_yolo(retain batch) + (1 − α) · L_forget(forget batch)`. `L_forget` = box loss + DFL loss + class loss, where the class loss is the ordinary BCE on background anchors, plus, at positive anchors, the bounded "negative label" term `softplus(z_bad)` (= −log(1 − σ(z_bad))) on the bad class's logit only. The other classes at positive anchors get no class loss, because the true class is unknown. Normalise as Ultralytics does (by the sum of target scores). lr 1e-3. | α {0.9, 0.99} × epochs {2, 5} |
| `scrub` | Teacher = the original model, frozen, eval mode. Student starts as a copy. Each epoch: if it is one of the first `m` epochs, first one **max pass** over the forget loader with loss `−KL_cls(teacher, student)` at positive anchors only. Then one **min pass** over the retain loader with loss `KL_cls(teacher, student) + KL_box(teacher, student) + L_yolo`. `KL_cls`: binary KL per class between sigmoid probabilities at temperature 4 (applied to the logits of both), summed over the 20 classes, averaged over anchors. `KL_box`: KL between the teacher's and the student's DFL bin distributions (softmax), averaged over anchors and the 4 sides. lr 1e-3. | m {1, 2} × epochs {3, 5} |
| `ssd` | Diagonal Fisher importance: mean over batches of squared gradients of the Ultralytics detection loss, once over 2,000 training-split images (seeded sample, labels as in that seed's original training data, so bad labels for forget images), once over all forget images (bad labels). Batch 16, no augmentation (letterbox only), BatchNorm in eval mode. Then for every **convolution weight** element with `I_forget > α · I_all`: multiply it by `min(λ · I_all / I_forget, 1)`. Nothing else changes. | α {10, 50} × λ {0.5, 1} |

Timing: the whole procedure inside `RunLog` (Fisher passes and teacher passes included, evaluation excluded).

**Tuning protocol (spec 9.3).** `scripts/unlearn_tune.py --model PATH --flip-id ID --method M` runs the four grid settings. For each it computes two numbers a practitioner has: the validation mAP50-95 (Ultralytics on the `val` view), and the **mean bad-class score** on the forget boxes. For each forget box, take the matched raw prediction (`match_boxes`, IoU ≥ 0.5). Its score of the bad class counts, and a missed box counts 0. Average over all forget boxes. Rule: among settings whose validation mAP50-95 is at most 1.0 point below the original model's, choose the lowest mean bad-class score. If none qualifies, choose the best validation mAP50-95. Write the choice and all four rows to `configs/unlearn/<model>-<flip_type>.yaml` (tracked, small, no paths).

## Interfaces

- `nmu.unlearn.unlearn(model, method: str, flip_id: str, hparams: dict, seed: int) -> tuple[nn.Module, dict]` (fixed in `docs/PLAN.md` 3.1). The dict has `method`, `hparams`, `wall_s`, `energy_kwh`, `steps`, and for SSD `n_dampened` (number of weight elements changed).
- `nmu.unlearn.losses.DetLoss(model)`: wraps the Ultralytics detection loss. `DetLoss.assign(preds, batch) -> Assignment` (`fg_mask`, `target_scores`, `assigned_cls`, `pred_scores_logits`, `pred_distri`). `DetLoss.yolo(preds, batch)`, `DetLoss.forget(preds, batch)` (the `L_forget` of NegGrad+), `kl_cls(t_logits, s_logits, mask, T=4.0)`, `kl_box(t_distri, s_distri, mask)`.
- `nmu.unlearn.loaders.make_loaders(flip_id: str, seed: int, batch: int = 16) -> tuple[DataLoader, DataLoader]` (retain, forget)
- `nmu.unlearn.ft.run(...)`, `nmu.unlearn.neggrad.run(...)`, `nmu.unlearn.scrub.run(...)`, `nmu.unlearn.ssd.run(...)`
- `nmu.unlearn.bad_score_mean(model, flip_id: str) -> float`
- Scripts: `scripts/unlearn.py --model PATH --flip-id ID --method M (--grid-index K | --selected | --hparams JSON) --seed S --run-id ID [--ref PATH] [--no-eval]` unlearns, saves, then evaluates with `nmu.eval.evaluate(..., out_dir=<checkpoint folder>)` (parts `test, forget, control`, plus `agreement` with the retraining model as reference if `--ref PATH` is given). `--hparams` takes explicit settings, for example `'{"epochs": 1, "lr0": 0.001}'` for FT, so the FT budget ablation (spec Section 13: FT for 1, 2, 5 and 10 epochs) can run without a code change. `--selected` reads `configs/unlearn/<model>-<flip_type>.yaml`. If the output checkpoint and `metrics.json` exist with a `DONE` marker, the script exits at once with code 0 (the queue may run a job twice). `scripts/unlearn_tune.py` as above, and it is idempotent in the same way.
- `--model` and `--ref` accept either a file path or a training run ID such as `T-yolov8n-confusion_r10_s0-e100`, which the script resolves to `runs_dir()/T/<run id>/weights/last.pt`. Reason: the queue stores job commands, and a command must never hold a data-root path. The queue runner that is already running fills in only `{views_dir}`, so do not invent other placeholders. `scripts/unlearn_tune.py --model` accepts run IDs in the same way.
- Run folder: `ckpt_dir()/A/<run_id>/` holds `model.pt`, `run_log.json`, `metrics.json`, `test_stats.npz`, `boxes.npz` and `DONE`.

## Review focus (failure modes no one asked about, but a user will hit)

1. A retain batch that contains a forget image. It would teach the bad label back. The retain loader must contain only retain IDs. Check this in a test.
2. The class loss of NegGrad+ pushes all 19 other classes up at forget anchors (ordinary BCE ascent does this). Only the bad class's logit may be pushed down. The others are masked.
3. The original models were saved in half precision. Load them as FP32 before editing, and save the result in FP32.
4. SCRUB's max steps make the student diverge (the loss goes to minus infinity). Gradient clipping and the limit of `m` max epochs keep it finite. A test must show that the losses stay finite.
5. SSD with BatchNorm in train mode would change running statistics during the Fisher passes. Keep BatchNorm in eval mode, and test that the running statistics are unchanged.

## Tasks

### Task 1: loss helper and loaders

**Files:** create `src/nmu/unlearn/__init__.py`, `src/nmu/unlearn/losses.py`, `src/nmu/unlearn/loaders.py`, `tests/test_unlearn_losses.py`.

- [ ] Step 1: tests:
  - `test_yolo_loss_matches_ultralytics` (`gpu`): `DetLoss.yolo` equals the Ultralytics loss on the same batch to 1e-5.
  - `test_assign_classes`: on a batch whose labels are all class 3, every positive anchor has `assigned_cls == 3`.
  - `test_forget_class_term`: with hand-made logits at positive anchors, the class term equals the sum of `softplus(z_bad)` over positive anchors, normalised as Ultralytics does. Its gradient is zero for every other class at positive anchors, and positive (pushing the logit down) for the bad class.
  - `test_kl_zero_for_identical`: `kl_cls` and `kl_box` are 0 for identical inputs, and positive otherwise.
  - `test_retain_loader_clean` (`slow`): over a full pass of the retain loader for `uniform_r05_s0`, no image ID is in the forget set.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

### Task 2: the four methods

**Files:** create `src/nmu/unlearn/ft.py`, `neggrad.py`, `scrub.py`, `ssd.py`, `tests/test_unlearn_methods.py`.

Tests use a small case so they run in minutes: a smoke `yolov8n` from M04 fine-tuned for 3 epochs on a tiny view where 32 images carry uniform bad labels (build it in the test with `make_view`), at `imgsz=320`. Its forget set is those 32 images.

- [ ] Step 1: tests (marked `slow` and `gpu`):
  - `test_each_method_lowers_bad_score`: for `neggrad_plus`, `scrub` and `ssd` (grid index 0, 1 epoch where epochs apply), `bad_score_mean` after unlearning is lower than before.
  - `test_ft_runs`: `ft` for 1 epoch finishes, changes weights, and returns FP32.
  - `test_losses_finite`: `scrub` with `m=2` for 2 epochs logs only finite losses.
  - `test_ssd_only_conv_weights`: SSD changes only convolution weights, exactly the elements where `I_forget > α · I_all`, and leaves BatchNorm running statistics unchanged.
  - `test_fp32_and_timing`: every method returns an FP32 module and a dict with `wall_s > 0` and `energy_kwh >= 0`.
  - `test_ssd_deterministic`: SSD twice with the same seed gives identical weights.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

### Task 3: tuning and scripts

**Files:** create `src/nmu/unlearn/tune.py`, `scripts/unlearn.py`, `scripts/unlearn_tune.py`, `tests/test_unlearn_tune.py`, `configs/unlearn/README.md`.

- [ ] Step 1: tests:
  - `test_selection_rule`: hand-made rows (validation mAP and bad score) give the setting the rule says, including the case where no setting qualifies.
  - `test_tune_writes_config` (`slow`, `gpu`, on the small case with 1 epoch per setting): `configs/unlearn/<model>-uniform.yaml` is written to a temporary folder with 4 rows and one choice.
  - `test_unlearn_script` (`slow`, `gpu`): `scripts/unlearn.py` on the small case writes the checkpoint, `run_log.json` and `metrics.json`, and the checkpoint loads with `YOLO()`.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

## Acceptance tests (the parent re-runs exactly these)

From the repository root, after `export PATH=$HOME/.pixi/bin:$PATH`:

```bash
pixi run test
pixi run pytest -q -m slow tests/test_unlearn_losses.py tests/test_unlearn_methods.py tests/test_unlearn_tune.py
pixi run lint
git status --short          # must be empty
```

You are done only when every test passes. Run them all and paste the full output into your report.

## Rules

- Talk to the team lead in very simple English: short sentences, few numbers.
- Never read or touch `private/`.
- Checkpoints and caches go under the data root. Never write the data-root path into a tracked file.
- The GPU may be running the training queue. Keep your GPU tests small. Never stop or pause the queue yourself. If memory runs out, tell the team lead.
- Work on `main`. Commit locally. **Never push.**
- No "Co-Authored-By: Claude" or "Generated with Claude" lines.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged.
- If something needs `sudo`, a login or any manual step, stop and tell the team lead exactly what to do.

## Closing step

1. Write `docs/modules/M07_report.md`: what you built, how each method is adapted to detection (one paragraph each), run times on the small case, the full output of every acceptance test, and open issues.
2. Commit it.
3. Tell the team lead: "M07 is done. Go back to the parent session and say done."
