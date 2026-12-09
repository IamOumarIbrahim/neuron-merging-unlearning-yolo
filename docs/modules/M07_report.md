# M07 report: unlearning methods for YOLO

All four methods work on YOLOv8n and YOLO11n. On the small test case each of NegGrad+, SCRUB and SSD lowers the mean bad-class score on the forget boxes. Every acceptance test passes (outputs at the end). Five commits, none pushed.

## What was built

| File | Content |
|---|---|
| `src/nmu/unlearn/losses.py` | `DetLoss`: the Ultralytics `v8DetectionLoss` with the anchor assignment exposed (`assign`, `yolo`, `forget`, `yolo_parts`, `forget_parts`). `forget_cls_loss`, `kl_cls`, `kl_box`. |
| `src/nmu/unlearn/loaders.py` | `UnlearnData` (the views of one run), `make_loaders` (retain and forget loaders), `check_disjoint`, `cycle` |
| `src/nmu/unlearn/common.py` | The shared loop: optimiser, learning-rate schedule, mixed precision, gradient clipping, copies of the model |
| `src/nmu/unlearn/ft.py`, `neggrad.py`, `scrub.py`, `ssd.py` | One file per method, each with `run(model, hparams, job)` |
| `src/nmu/unlearn/__init__.py` | `unlearn`, `GRIDS`, `grid_hparams`, `resolve_hparams`, `bad_score_mean` |
| `src/nmu/unlearn/tune.py` | The tuning protocol: `tune`, `select` (the rule), the config file |
| `src/nmu/unlearn/jobs.py` | One run of `scripts/unlearn.py`: model and run-ID lookup, the settings, the run folder, idempotence |
| `scripts/unlearn.py`, `scripts/unlearn_tune.py` | Command lines |
| `configs/unlearn/README.md` | Format of the tuned-settings files |
| `tests/test_unlearn_losses.py`, `test_unlearn_methods.py`, `test_unlearn_tune.py`, `tests/unlearn_case.py` | 21 fast and 14 slow tests, and the small case |

Changed outside `nmu.unlearn`: `nmu.eval.run.raw_predictions` and `nmu.eval._raw_pass` take an optional `imgsz` (default 640, so every metric is unchanged). The fake `raw_predictions` in `tests/test_evaluate.py` takes the new keyword too. Reason: the small test models are trained at 320 px, and their bad score at 640 px was meaningless (0.011 at 640 against 0.062 at 320 for the same model).

## How each method is adapted to detection

**Shared parts.** `DetLoss.assign` runs the Ultralytics task-aligned assigner on the model's current predictions, with the bad labels as targets. Its positive anchors (`fg_mask`) and their assigned class (`assigned_cls`, the bad class) are what forgetting acts on. `DetLoss.yolo` calls the same Ultralytics pieces in the same order, so it equals the Ultralytics loss (tested on both models). Losses use Ultralytics units: each term is normalised by the target-score sum, multiplied by its gain, and the total by the batch size. So a learning rate means the same step size in the custom loops as in FT. The custom loops use SGD with Nesterov momentum 0.937, weight decay 5e-4 on weights only (not on BatchNorm or biases), as Ultralytics builds it. The learning rate falls linearly to 1% over all steps, with no warm-up. Gradients are clipped to norm 10. Mixed precision runs as in Ultralytics (16-bit autocast, gradient scaler), and the weights stay in 32-bit floats (FP32). The distribution focal loss (DFL) projection stays frozen. The retain loader reads `retain_r<rate>_s<seed>` and the forget loader `forget_bad_<flip_id>`, both with Ultralytics training augmentation with mosaic, mixup, cutmix and copy-paste off, shuffled from the run seed (forget: seed + 1). `make_loaders` refuses a retain view that holds a forget image.

**FT.** `train_module` on a copy of the model, on the retain view, with SGD, `lr0` from the grid, `lrf` 0.01, no warm-up, `close_mosaic = epochs`, batch 16 and `nbs` 16. The result is the trainer's exponential moving average (EMA) model in FP32. Ultralytics validates the last epoch even with `val=False`. That is evaluation, so FT validates on a 16-image view (`ft-val16`) to keep it out of the measured time. The Ultralytics run folder `runs/A/<run_id>/` keeps its logs. Its weights are deleted, because the job saves the model itself.

**NegGrad+.** Each step backpropagates `alpha * L_yolo(retain batch)`, then `(1 - alpha) * L_forget(forget batch)`, then takes one optimiser step. Backpropagating each part at once keeps only one batch's graph in memory. `L_forget` has the ordinary box and DFL losses and the ordinary class binary cross-entropy (BCE) on background anchors. At positive anchors it has only `softplus(z_bad)` on the bad class. A test checks that the gradient is zero for the other 19 classes at positive anchors and positive (pushing down) for the bad class. One epoch is one pass over the retain loader, with a forget batch drawn alongside each retain batch, cycling through the forget set.

**SCRUB.** The teacher is a frozen eval-mode copy, the student a trainable copy. In each of the first `m` epochs, one max pass over the forget loader with `-KL_cls(teacher, student)` at positive anchors only, where KL is the Kullback-Leibler divergence. Then, every epoch, one min pass over the retain loader with `KL_cls + KL_box + L_yolo`, where the KL terms cover all anchors. `KL_cls` is the binary KL per class between `sigmoid(logit / 4)` of both models, summed over 20 classes and averaged over anchors. `KL_box` is the KL between the DFL bin distributions, averaged over anchors and the 4 sides. One learning-rate schedule covers all max and min steps. A non-finite loss stops the run with an error, so a diverged model is never saved.

**SSD.** Fisher importance is the mean over batches of the squared gradient of the batch-mean YOLO loss. It is computed once over 2,000 images drawn with the seed from the original model's training view (bad labels on forget images) and once over all forget images. Settings: batch 16, letterbox only, eval mode, FP32 and deterministic kernels. The model in eval mode keeps its BatchNorm statistics (tested). Then every `nn.Conv2d` weight element with `I_forget > alpha * I_all` is multiplied by `min(lam * I_all / I_forget, 1)`. Biases, BatchNorm and the DFL are untouched. The test checks that exactly these elements change and that two runs give identical weights.

**Timing.** `unlearn()` runs the whole method inside `RunLog` (data loading, teacher and Fisher passes included). `wall_s` and `energy_kwh` come from that segment. Evaluation runs after it.

## Interface additions

| Addition | Why |
|---|---|
| `unlearn(..., *, data, out_dir, run_id, batch, workers)` | `data` replaces the study views (tests). `out_dir` holds `run_log.json`. `run_id` names FT's Ultralytics folder. |
| `bad_score_mean(model, flip_id=None, *, view, batch, imgsz=640)` | `view` and `imgsz` for the small case |
| `make_loaders(..., *, data, imgsz, workers)` | Same reason |
| `scripts/unlearn.py`: `--hparams` combines with `--grid-index` or `--selected` | Parent's request: `--selected --hparams '{"epochs": 1}'` keeps the tuned `lr0`. `--grid-index` and `--selected` exclude each other. Labels in `metrics.json`: `c2`, `selected:c1`, `selected:c1+override`, `custom`. Test: `test_selected_merge`. |
| `scripts/unlearn.py`: `--model-name`, `--config-dir`, `--out-root`, `--batch`, `--workers`, `--eval-batch`. Test hooks: `--data`, `--limit` | Defaults are the study's |
| `scripts/unlearn_tune.py`: `--seed`, `--model-name`, `--config-dir`, `--work-root`, `--val-view`, `--batch`, `--workers`, `--eval-batch`. Test hooks: `--hparams`, `--data` | Same |
| Run folder also holds `unlearn.json` (what ran, time, energy) and `loss_log.json` (one row per step) | A job that stopped after saving the model only evaluates when started again |
| Hyperparameters with fixed defaults: `lr` (NegGrad+, SCRUB, 1e-3), `T` (SCRUB, 4), `n_general` (SSD, 2,000) | Recorded in every run's `hparams` |

`--model` and `--ref` take a file or a training run ID (`T-<model>-<view>-e<epochs>`). The run must have its `DONE` file, because an unfinished run's `last.pt` is a model in the middle of training. A run folder that already holds other settings is an error, never a silent reuse. Example job command for M08b-1:

```
pixi run python scripts/unlearn.py --model T-yolov8n-confusion_r10_s0-e100 --flip-id confusion_r10_s0 --method scrub --selected --seed 0 --run-id A-yolov8n-confusion_r10_s0-scrub-sel --ref T-yolov8n-retain_r10_s0-e100
```

## The small test case and two test changes

The small case (`tests/unlearn_case.py`) has 256 training images at 320 px: 224 retain images and 32 forget images with the uniform bad labels of `uniform_r05_s0`. Two changes from the prompt:

| Change | Reason (measured) |
|---|---|
| The original model is the smoke YOLOv8n fine-tuned for 30 epochs, not 3 | After 3 epochs it had barely learned the bad labels: bad-class score 0.06 against 0.25 for the true class. No method could show forgetting from that. After 30 epochs: bad 0.215, true 0.221, BLP 0.55. Trained once (about 1 minute) and kept on the data disk. |
| SCRUB runs c0 as it is (m = 1, 3 epochs) in `test_each_method_lowers_bad_score`. The other methods use 1 epoch. | With 1 epoch SCRUB gets 2 max steps and 14 min steps, and its bad score moved by noise only (0.215 to 0.230, and 0.214 with no max step). With c0 it falls to 0.171. The run takes about 3 seconds. |

## Run times on the small case

320 px, batch 16, 2 loader workers, block T training on the same GPU. Grid setting c0, 1 epoch except SCRUB.

| Method | Setting | Steps | Wall *s* | Energy *Wh* | Bad score (original 0.215) |
|---|---|---|---|---|---|
| FT | epochs 1, lr0 1e-3 | 14 | 4.7 | 0.110 | 0.184 |
| NegGrad+ | alpha 0.9, epochs 1 | 14 | 1.6 | 0.043 | 0.204 |
| SCRUB | m 1, epochs 3 | 44 | 2.5 | 0.071 | 0.171 |
| SSD | alpha 10, lam 0.5 | 18 batches | 4.8 | 0.144 | 0.137 |

The same views at 640 px (1 epoch, m = 1 for SCRUB): peak GPU memory 1.8 GiB (FT), 1.9 GiB (NegGrad+), 2.1 GiB (SCRUB) and 3.2 GiB (SSD, FP32). These short runs are dominated by start-up, so they do not predict block A times.

## Check on a real model

`scripts/unlearn.py` ran end to end on `T-yolo11n-confusion_r05_s0-e100`: SSD c0 with `n_general` 300 (for speed), batch 8, reference `T-yolo11n-retain_r05_s0-e100`, evaluation limited to 16 images per view. It wrote every file, recorded the run ID as the source, and took 24 s. It dampened 118,668 of 2,593,568 convolution weights (4.6%). A second run through `unlearn()` with the same setting at batch 16 compared the model with the original:

| Model | Test mAP50-95 (first 16 images) | Bad score (forget set) |
|---|---|---|
| Original | 0.587 | 0.103 |
| SSD c0, `n_general` 300, batch 16 | 0.108 | 0.001 |
| SSD c0, `n_general` 300, batch 8 (the script run) | 0.105 | not measured |

See open issue 1.

## Open issues

1. **SSD with alpha 10 may be too strong for detection.** In the check above it removed the bad labels and most of the accuracy. It used 300 general images instead of 2,000, which makes the general importance noisier, so the full setting may dampen less. The tuning rule rejects any setting that loses more than 1.0 point, so a broken setting is never chosen, but if all four lose more, the rule takes the best of them. A run with 2,000 images ran out of GPU memory next to block T (SSD on YOLO11n needs about 3.7 GB at batch 16 in FP32). It can run once the GPU is free. Worth a look at the SSD tuning rows before block A.
2. **SCRUB's max steps are weak at the start.** Teacher and student begin equal, so the KL gradient is small. On the small case most of SCRUB's effect came from the min passes (bad score 0.165 with no max step at 3 epochs, 0.171 with m = 1, 0.151 with m = 2). In block A a max pass has about 93 steps (10% rate), not 2.
3. **Mixed precision skips the first few steps.** The gradient scaler skipped 3 of 14 NegGrad+ steps and 4 of 16 SCRUB steps on the small case. Ultralytics training does the same (M04 report). It matters only for very short runs.
4. **FT time includes Ultralytics start-up** (AMP check, dataset scan, a 16-image validation). The custom loops have no such cost. The difference is a few seconds per run.
5. **Block A times are not measured.** Block T used the GPU. The parent can time one FT, NegGrad+ and SCRUB epoch on a real retain view when the GPU is free.
6. **Test data stays on the data disk:** views `m07-*`, `ft-val16` and the `-first8` and `-first16` limited views, and the small original model under `runs/test_m07/`. The first run of the slow tests trains that model once.

## Acceptance output

```
$ pixi run test
✨ Pixi task (test): pytest -q -m "not slow"
........................................................................ [ 37%]
........................................................................ [ 75%]
................................................                         [100%]
192 passed, 86 deselected in 50.67s
(exit 0)

$ pixi run pytest -q -m slow tests/test_unlearn_losses.py tests/test_unlearn_methods.py tests/test_unlearn_tune.py
..............                                                           [100%]
=============================== warnings summary ===============================
tests/test_unlearn_losses.py: 4 warnings
tests/test_unlearn_methods.py: 44 warnings
tests/test_unlearn_tune.py: 16 warnings
  /home/oumar/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/multiprocessing/popen_fork.py:66: DeprecationWarning: This process (pid=949397) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
14 passed, 21 deselected, 64 warnings in 96.96s (0:01:36)
(exit 0)

$ pixi run lint
✨ Pixi task (lint): ruff check src tests scripts
All checks passed!
(exit 0)

$ git status --short
(end)
```

The empty `git status --short` was taken after the last code commit (`2fac7ac`) and before this report was written.
