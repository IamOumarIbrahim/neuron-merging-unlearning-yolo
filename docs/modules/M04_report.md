# M04 report: training wrapper, run log and speed test

## What was built

| File | Content |
|---|---|
| `configs/recipe.yaml` | The shared recipe, exactly the table of the spec (16 keys). |
| `src/nmu/runlog.py` | `RunLog`, `gpu_energy_counter()`, GPU and package info, power sampling. |
| `src/nmu/train.py` | `load_recipe`, `train`, `train_module`, `smoke_views`, helpers. |
| `scripts/train.py` | CLI for one run (`--key value` overrides) and `--smoke`. |
| `scripts/throughput.py` | Timed training for the speed test. Appends to a CSV. |
| `tests/test_runlog.py`, `tests/test_train.py`, `tests/test_train_module.py`, `tests/test_train_fast.py` | 10 fast + 12 slow/GPU + 4 helper tests. |

Three commits, none pushed.

## How it works

**Run log.** `RunLog` is one segment per `with` block. It rewrites `run_log.json` every 2 seconds. A job killed by a reboot still leaves its wall time and energy, and the next start marks that segment `interrupted`. Totals add up over segments. The host name and the personal paths are never stored: the data root is written as `$NM_DATA_ROOT`, the repository as `$REPO`, the home folder as `~`. The "Transferred X/Y items" line is caught from the Ultralytics logger.

**Energy.** On this PC (RTX 4060, driver 620.73) NVML says "Not Supported" for both `nvmlDeviceGetTotalEnergyConsumption` and `nvmlDeviceGetPowerUsage`. `nvidia-smi` shows `N/A` for power draw too. The NVML power *sample buffer* (`nvmlDeviceGetSamples`, about 50 samples per second) does work. So `RunLog` integrates the mean of those samples once per second. The counter is used when it works. A counter that goes down gives the sampled value, never a negative number. A segment with no measurement at all has `energy_kwh: null`.

**`train()`.**
- `DONE` exists: return at once.
- `last.pt` exists and is not finished: `YOLO(last.pt).train(resume=True)`. Before that, `results.csv` is cut to the rows that the checkpoint covers, so a kill between the CSV write and the checkpoint save does not leave a double row.
- `last.pt` is the final one but `DONE` is missing (crash at the very end): no training, no "nothing to resume" error. It only writes `metrics.json` and `DONE`.
- `last.pt` cannot be read: it is renamed to `last.pt.corrupt` and the run starts again.
- Different `epochs` than the existing run: `ValueError`. It never silently trains something else.
- Else: start from `pretrained(model + ".pt")`.

**`train_module()`.** A `DetectionTrainer` subclass whose `setup_model` and `get_model` return the given module. The stock trainer would rebuild the model from the YAML. The module is trained in place and ends on the GPU. The returned module is the trainer's EMA copy, which is FP32 in memory (the FP16 conversion only happens on a copy when `last.pt` is saved). It is also saved as `weights/last_fp32.pt` (`{"model": ...}`, loads with `YOLO()`, tensors are bit-for-bit equal to the returned module). A finished run is not trained again: `last_fp32.pt` is loaded. A crashed job starts from the beginning. A model whose class count differs from the data gives a `ValueError`.

**`throughput.py`.** Epochs 2 and 3 only. `seconds` is the whole epoch (training and validation), `images_per_second` is training images divided by that, `peak_gpu_mem_gb` is the peak reserved GPU memory in the epoch. It sets `close_mosaic=0`, because a 3-epoch run with `close_mosaic=10` would never use mosaic and would look too fast. Not run on the full data (the parent does that).

## Smoke-run times (`scripts/train.py --smoke`, imgsz 320, 64 training images, 2 epochs)

| Run | Wall | Energy | Transfer | mAP50-95 (smoke32) |
|---|---|---|---|---|
| `smoke-yolov8n` | 7.7 s | 0.00012 kWh | 355/355 | 0.404 |
| `smoke-yolo11n` | 4.1 s | 0.00007 kWh | 499/499 | 0.391 |

The whole command took 14 s.

## Things the parent should know

1. **NVML energy is not supported on this GPU.** The numbers come from the power sample buffer. They are an estimate, good enough for ratios between runs. If the paper reports kWh, say how it was measured.
2. **Pretrained transfer is 355/355, not "class branch re-initialised".** This Ultralytics version (8.4.226) copies COCO class rows into the VOC head by class name, and rebuilds the class branch at the pretrained width. VOC names that equal COCO names get the COCO rows. The rest start fresh. Spec 8 expects a re-initialised class branch, so the spec text needs a change, or `cls_remap=False` must be tested. It is the same for every run, so comparisons are fair. I did not change it.
3. **`nbs=64` means one optimiser step per 64 images.** With batch 16, Ultralytics steps every 4 batches. With AMP, the first step is also skipped by the gradient scaler. A 64-image epoch is therefore 1 skipped step and the weights do not move at all. Full runs do not care. **Short fine-tunes (M07 unlearning, repair after merging) must set `nbs` equal to `batch`**, or they will change nothing. My `train_module` test uses `batch=4, nbs=4` for this reason.
4. `cache` stays `false` in the recipe. The speed test decides `ram` or `disk`.
5. `train_module` has no resume. It trains the given object in place. Pass a copy if the original is still needed.
6. On a resume, only the settings that Ultralytics allows to change are taken from the call. The rest come from the checkpoint (Ultralytics prints a warning).
7. `.gitignore` already ignores `runs/` and `*.pt`, so `git status` alone cannot show that a run wrote into the repository. `test_nothing_in_repo` walks the whole repository tree before and after and compares.

## Acceptance output

```
$ pixi run test
✨ Pixi task (test): pytest -q -m "not slow"
........................................................................ [ 69%]
................................                                         [100%]
104 passed, 51 deselected in 15.63s

$ pixi run pytest -q -m slow tests/test_runlog.py tests/test_train.py tests/test_train_module.py
............                                                             [100%]
=============================== warnings summary ===============================
tests/test_train.py: 6 warnings
tests/test_train_module.py: 6 warnings
  /home/oumar/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/multiprocessing/popen_fork.py:66: DeprecationWarning: This process (pid=679872) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
12 passed, 10 deselected, 12 warnings in 25.99s

smoke-yolov8n: wall 7.7 s, energy 0.00011805834284224002 kWh, transfer {'transferred': 355, 'total': 355}, mAP50-95 0.40447
smoke-yolo11n: wall 4.1 s, energy 6.572758448912022e-05 kWh, transfer {'transferred': 499, 'total': 499}, mAP50-95 0.39056
(smoke command exit 0, 14 s)

✨ Pixi task (lint): ruff check src tests scripts
All checks passed!

$ git status --short
(end)
```

The empty `git status --short` above was taken after the smoke run and before this report was written.

## Open issues

- The full-size throughput run and the cache decision (`false`, `ram` or `disk`) are for the parent.
- `RunLog` samples the GPU of index 0 only (one GPU in this project).
- The resume test kills the job after the first epoch row. A kill in the middle of the `last.pt` write is handled (unreadable file starts again) but is not tested.
