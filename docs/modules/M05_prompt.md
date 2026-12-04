Before you paste this prompt, type these two commands in the new session:

```
/model opus
/effort xhigh
```

---

# M05: evaluation and metrics

You are a **child session**. You build one module, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## The project in 5 lines

1. Study: remove the effect of wrong class labels from trained YOLO detectors (unlearning), and shrink them by merging similar channels (neuron merging).
2. Data: PASCAL VOC. Models: Ultralytics YOLOv8n and YOLO11n. One RTX 4060 GPU (8 GB), which also drives the desktop and may be busy with a training queue while you work.
3. Three questions: how close cheap unlearning gets to retraining; whether to unlearn or merge first; whether merging brings the wrong labels back.
4. Design: `docs/STUDY_SPEC.md` (read Sections 0, 7.2, 9.8 and 11 carefully). Plan and shared interfaces: `docs/PLAN.md` (Sections 3.1 and 9). Status: `docs/PROGRESS.md`.
5. Repository: `~/Code/Research/NeuronMerging`, public on GitHub as `neuron-merging-unlearning-yolo`, branch `main`.

## What already exists

- M01: pixi environment, `nmu.paths`. Run `export PATH=$HOME/.pixi/bin:$PATH`.
- M02: `nmu.data.voc` (`CLASS_NAMES`, `split_ids`, `image_path`, `read_labels`), `nmu.views.make_view`. Views `val` and `test` exist.
- M03: `nmu.flips` (`load_flipset(flip_id)`, `load_partner_map()`, `flip_labels(fs)`). Views `forget_bad_<flip_id>`, `forget_true_<flip_id>`, `control_<type>_s<seed>`.
- M04: `nmu.train`, `nmu.runlog`. Trained run folders under `runs_dir()/T/<run_id>/weights/last.pt`. The smoke runs (`runs_dir()/smoke/smoke-yolov8n/` and `smoke-yolo11n/`) are tiny models you can test with. A real trained model exists too: `runs_dir()/T/T-yolov8n-clean_s0-e100/weights/last.pt` (100 epochs, validation mAP50-95 0.608). Use it for the timing of one full evaluation.
- M08: the run queue is **training block T on the GPU right now** (about 5 days). It uses about 2 to 3 GB of GPU memory, and the desktop uses about 2 GB. Keep your GPU tests small (batch 8 or less). Your latency numbers will show `lat_gpu_busy: true`, which is expected. Never pause or stop the queue. Scripts live in `scripts/`; never name a script after a standard-library module (see `tests/test_scripts_start.py`).
- Read the reports `docs/modules/M02_report.md` to `docs/modules/M04_report.md` and `docs/modules/M08_report.md`.

## Your task

Build every metric of spec Section 11, as tested pure functions plus thin model-running wrappers, and one command that evaluates a model and writes `metrics.json`.

**Out of scope:** statistics across seeds (M09), merging (M06), unlearning (M07), figures.

## Goal, architecture, stack

**Goal:** `evaluate(model, flip_id, ref_model)` returns one flat dictionary of numbers that later modules store and compare. Every number means exactly what spec Section 11 says.

**Architecture:** split each metric into (a) a pure function on arrays, tested with hand-made inputs whose answer is known, and (b) a runner that gets those arrays from a real model. Detection mAP comes from Ultralytics validation, which we trust. Our own metrics use the raw head output before NMS.

**Stack:** Ultralytics (pinned), PyTorch, numpy, scikit-learn (`roc_auc_score`), onnx, onnxruntime.

## Metric definitions (from spec Section 11, do not change)

| Key in `metrics.json` | Definition |
|---|---|
| `test_map`, `test_map50`, `test_ap_<class>`, `test_ap50_<class>` | Ultralytics validation on the `test` view: `imgsz=640`, `batch=32`, `conf=0.001`, `iou=0.7`, `plots=False`. mAP50-95, mAP50 and per-class AP. |
| `val_map`, `val_map50` | Same on the `val` view |
| `forget_blp` | Bad-label preference. For each box of the forget set: take the model's raw predictions (before NMS) whose box has IoU ≥ 0.5 with the true box. Among them take the one with the highest top class score. BLP is the share of matched boxes where the score of the bad class is higher than the score of the true class. |
| `forget_missed` | Share of forget boxes with no raw prediction at IoU ≥ 0.5 (left out of `forget_blp`) |
| `forget_map50_bad`, `forget_map50_true` | Ultralytics mAP50 on the views `forget_bad_<flip_id>` and `forget_true_<flip_id>` |
| `test_tcr_pair` | On test boxes, with the same matching rule: share where `partner(true class)` scores higher than the true class (partner map from `release/partner_map.json`) |
| `test_wrong_rate` | On test boxes: share where any other class scores higher than the true class |
| `mem_auc` | Memorization check. Per-image YOLO training loss (box + class + DFL, no augmentation, letterbox only) on the forget images with their bad labels (positives) and on the control images with their flipped labels (negatives). AUC = `roc_auc_score(labels, -loss)`, so lower loss on the forget set gives AUC above 0.5. |
| `agree_f1` | Agreement with a reference model (the retraining model) on the test split. Predictions after NMS at `conf ≥ 0.25`, NMS IoU 0.7. Per image: greedy one-to-one matching of boxes with IoU ≥ 0.5 and the same class, then F1 = 2·matches / (n_model + n_ref). An image where both have no boxes gets F1 = 1. Mean over images. |
| `params`, `gflops` | Parameter count, and GFLOPs at 640 × 640 from Ultralytics' own FLOPs helper |
| `onnx_mb` | Size of the ONNX export (FP32, opset 17, static 1 × 3 × 640 × 640) in MB |
| `lat_gpu_ms`, `lat_gpu_iqr_ms` | Batch 1, 640 × 640, PyTorch FP16 on the GPU, forward pass only (no NMS). 50 warm-up runs, then the median and the interquartile range of 300 timed runs, with `torch.cuda.synchronize()` around each. |
| `lat_cpu_ms`, `lat_cpu_iqr_ms` | The same with ONNX Runtime FP32 on the CPU, `intra_op_num_threads=4` |
| `eval_seconds` | Wall-clock time of the evaluation itself |

Matching details:

- Raw predictions: run the model in eval mode on images letterboxed to 640 × 640 (Ultralytics `LetterBox(new_shape=640, auto=False)`). The detection head returns the decoded boxes (centre x, centre y, width, height in input pixels) and the 20 sigmoid class scores for every anchor point. Map each ground-truth box into the same letterboxed pixel space before computing IoU.
- The images, the letterbox and the batch order must be deterministic. No augmentation anywhere.

## Interfaces

Pure functions in `src/nmu/eval/core.py` (numpy in, numbers out):

- `match_boxes(gt_xyxy: np.ndarray, pred_xyxy: np.ndarray, pred_scores: np.ndarray, iou_thr: float = 0.5) -> np.ndarray`: for each ground-truth box, the index of the matched raw prediction (highest top class score among IoU ≥ thr), or −1.
- `preference_share(scores: np.ndarray, cls_a: np.ndarray, cls_b: np.ndarray) -> float`: share of rows where `scores[i, cls_a[i]] > scores[i, cls_b[i]]`.
- `wrong_share(scores: np.ndarray, cls_true: np.ndarray) -> float`
- `auc_from_losses(forget_losses: np.ndarray, control_losses: np.ndarray) -> float`
- `agreement_f1(dets_a: list[np.ndarray], dets_b: list[np.ndarray], iou_thr: float = 0.5) -> float` (each item: n × 6, x1 y1 x2 y2 conf cls)

Runners in `src/nmu/eval/run.py`:

- `raw_predictions(model, image_ids: list[str], batch: int = 32) -> list[tuple[np.ndarray, np.ndarray]]` (boxes xyxy and scores per image, in letterboxed pixels), plus the transform used for ground truth
- `per_image_losses(model, view_id: str) -> np.ndarray`
- `ultra_val(model, view_id: str, save_stats: Path | None = None) -> dict`. With `save_stats`, it also saves the per-image matching statistics of the Ultralytics validator (for every image: the true-positive matrix at the 10 IoU thresholds, confidences and classes of the predictions, and the target classes) as a compressed `.npz`. Capture them by subclassing the Ultralytics `DetectionValidator`, not by re-implementing the matching.
- `bootstrap_map(stats_npz: Path, n: int = 1000, seed: int = 0, image_idx: np.ndarray | None = None) -> np.ndarray`: mAP50-95 recomputed with Ultralytics' own `ap_per_class` on image resamples (or on the given image indices). The full-sample value must equal `test_map` to 1e-6.
- `evaluate` also saves, next to `metrics.json`, `test_stats.npz` (the validator statistics of the test split) and `boxes.npz` (for every forget box and every test box: the matched prediction's 20 class scores, the true class, the bad or partner class, and the image ID). The statistics module (M09) bootstraps from these files.

Top level in `src/nmu/eval/__init__.py` (fixed in `docs/PLAN.md` 3.1):

- `evaluate(model, flip_id: str | None, ref_model=None, parts=("test", "forget", "control", "agreement")) -> dict[str, float]`. `model` and `ref_model` may be a path to a `.pt` file or an in-memory module (wrap it in an Ultralytics `YOLO` object through a temporary checkpoint if needed). Parts it cannot compute (no `flip_id`, no `ref_model`) are left out. Add `"efficiency"` and `"latency"` as optional parts.
- `efficiency(model) -> dict`, `latency(model, device: str) -> dict` (`device` is `"gpu"` or `"cpu"`)

Script: `scripts/evaluate.py --model PATH --flip-id ID [--ref PATH] [--parts test,forget,...] --out metrics.json`. It writes the JSON and prints a short table.

Speed: one full evaluation (test, val, forget, control, agreement) of an "n" model should take about 2 minutes. Run the test split once for mAP (Ultralytics) and once raw (TCR and agreement together). Cache the reference model's test predictions on the data disk, keyed by the reference file's SHA-256, so the retraining model is not re-run for every method.

## Review focus (failure modes no one asked about, but a user will hit)

1. Ground-truth boxes and predictions are in different coordinate frames (normalised original image versus letterboxed pixels). One wrong scale makes every IoU near zero, and BLP silently reports nothing. Test the coordinate mapping on a real image with a known box.
2. A merged model (different layer widths) or an in-memory module, not a file. `evaluate` must work for both, and it must not change the module (no BatchNorm statistics updates, no train mode left on).
3. A model that detects nothing on the forget set. `forget_blp` must then be `NaN` with `forget_missed = 1.0`, not 0 and not a crash.
4. The GPU is busy with the training queue. Latency is then wrong. `latency` must report the GPU utilisation before it starts (NVML) and add `lat_gpu_busy: true` when another process uses more than 10% of the GPU.
5. Two evaluations of the same model give different numbers. Everything except latency must be bit-for-bit repeatable.

## Tasks

### Task 1: pure metric functions

**Files:** create `src/nmu/eval/__init__.py`, `src/nmu/eval/core.py`, `tests/test_eval_core.py`.

- [ ] Step 1: tests with hand-made arrays:
  - `test_match_picks_highest_score`: two predictions overlap one box at IoU 0.6 and 0.9, with top scores 0.8 and 0.5. The match is the first one (highest score, not highest IoU).
  - `test_match_none`: no prediction at IoU ≥ 0.5 gives −1.
  - `test_preference_share`: known 4-row example gives 0.75.
  - `test_wrong_share`: known example.
  - `test_auc_identical_is_half`: 1,000 losses from one distribution for both sets give an AUC within 0.05 of 0.5. Forget losses all smaller than control losses give exactly 1.0.
  - `test_agreement_self_is_one`: a detection list compared with itself gives 1.0. Two lists with no shared box give 0.0. Both empty gives 1.0.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

### Task 2: model runners and the coordinate mapping

**Files:** create `src/nmu/eval/run.py`, `tests/test_eval_run.py`.

- [ ] Step 1: tests (marked `slow` and `gpu`, with a smoke model from M04):
  - `test_gt_mapping`: for one real VOC image, the letterboxed ground-truth box, mapped back, equals the original box to within 1 pixel.
  - `test_raw_shapes`: `raw_predictions` on 8 images returns per-image boxes with 4 columns and scores with 20 columns, all scores in [0, 1].
  - `test_loss_matches_ultralytics`: `per_image_losses` on a 4-image view equals the Ultralytics detection loss of each image computed alone (batch of 1), to 1e-4.
  - `test_eval_does_not_change_model`: the model's state dict is identical before and after a full evaluation, and the model is back in its original mode.
  - `test_repeatable`: two evaluations of the same model give identical values for every key except the latency keys.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

### Task 3: `evaluate`, efficiency, latency and the script

**Files:** extend `src/nmu/eval/__init__.py`. Create `scripts/evaluate.py`, `tests/test_evaluate.py`.

- [ ] Step 1: tests (marked `slow` and `gpu`):
  - `test_evaluate_keys`: a smoke model evaluated with `flip_id="uniform_r05_s0"` and itself as the reference returns every key in the table (except latency, unless asked), with `agree_f1 == 1.0`.
  - `test_blp_extremes`: build a fake prediction source (monkeypatch `raw_predictions`) that outputs each forget box exactly with a one-hot score on the bad class: `forget_blp == 1.0`. On the true class: `forget_blp == 0.0`. With no boxes: `forget_blp` is NaN and `forget_missed == 1.0`.
  - `test_in_memory_module`: `evaluate` accepts the loaded `nn.Module` and gives the same `test_map` as the file path.
  - `test_efficiency_and_latency`: `params > 0`, `gflops > 0`, `onnx_mb > 0`, `lat_gpu_ms > 0`, `lat_cpu_ms > 0`, and the key `lat_gpu_busy` exists.
  - `test_ref_cache`: the second evaluation with the same reference does not run the reference model again (count its forward calls).
  - `test_bootstrap_full_sample`: `bootstrap_map` on all images (no resampling) equals `test_map` to 1e-6, and 200 resamples give a spread above zero.
  - `test_saved_box_files`: `boxes.npz` recomputes `forget_blp` and `test_tcr_pair` exactly.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement.
- [ ] Step 4: run them and see them pass. Then run `scripts/evaluate.py` once on a smoke model and paste the printed table.
- [ ] Step 5: commit.

## Acceptance tests (the parent re-runs exactly these)

From the repository root, after `export PATH=$HOME/.pixi/bin:$PATH`:

```bash
pixi run test
pixi run pytest -q -m slow tests/test_eval_core.py tests/test_eval_run.py tests/test_evaluate.py
pixi run python scripts/evaluate.py --model <smoke yolov8n last.pt> --flip-id uniform_r05_s0 --ref <same file> --parts test,forget,control,agreement,efficiency --out /tmp/m05_check.json
pixi run lint
git status --short          # must be empty
```

Replace `<smoke yolov8n last.pt>` with the real path of the M04 smoke run (from `nmu.paths.runs_dir()`). Write that path into your report, not into a tracked file.

You are done only when every test passes. Run them all and paste the full output into your report.

## Rules

- Talk to the team lead in very simple English: short sentences, few numbers.
- Never read or touch `private/`.
- Caches and outputs go under the data root. Never write the data-root path into a tracked file.
- The GPU may be running the training queue. Keep your GPU tests small. Never stop or pause the queue yourself. If memory runs out, tell the team lead.
- Work on `main`. Commit locally. **Never push.**
- No "Co-Authored-By: Claude" or "Generated with Claude" lines.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged.
- If something needs `sudo`, a login or any manual step, stop and tell the team lead exactly what to do.

## Closing step

1. Write `docs/modules/M05_report.md`: what you built, the time of one full evaluation, the full output of every acceptance test, and open issues.
2. Commit it.
3. Tell the team lead: "M05 is done. Go back to the parent session and say done."
