# M06b fix 1 report: NM-SiLU with an intercept

## Summary

- `nm_silu` now fits `SiLU(S z + B) ≈ α SiLU(z) + δ` by least squares with an intercept and puts `δ` back in every consumer.
- The M06b version is kept as `nm_silu_noshift`. Its result is bit-identical to M06b's `nm_silu` (tested on both COCO models).
- The intercept helps a lot against `nm_silu_noshift` in the head of the smoke models. It is still below `nm_vanilla` there (table below).
- Every acceptance test passes.

## What changed

| File | Change |
|---|---|
| `src/nmu/compress/nm.py` | New `silu_affine(S, B, mu, sigma) -> (α, δ)`: `α = Cov(f, g) / Var(g)`, `δ = E[f] − α E[g]`, 64-node Gauss–Hermite, `|sigma|` used. If `Var(g)` is 0 (numerically: below `1e-20 E[g²]`) it returns `(S, 0)`. `plan` handles three methods through `ctx["method"]`: `nm_silu` (new), `nm_silu_noshift` (`silu_alpha`, the M06b code path) and `nm_vanilla`. An unknown method name raises `ValueError`. With several producers, `α` and `δ` are means over producers. In a group that feeds an SPPF block, `nm_silu` drops a removed channel with `α < 0` (no compensation, no shift). |
| `src/nmu/compress/engine.py` | New optional `MergePlan.consumer_shift` (one value per cluster member, the kept member's value must be 0, checked by `check`). `_add_consumers` adds `δ × Σ (kernel values of every copy of the member)` per consumer output channel, read from the unchanged weights. With a BatchNorm after the consumer, this is subtracted from its running mean. Otherwise it is added to the conv bias. A consumer with neither raises `ValueError`. New helper `consumer_bn(model, conv_name)`. |
| `src/nmu/compress/__init__.py` | Registers `nm_silu_noshift`. Docstrings. |
| `scripts/compress.py` | Docstring lists `nm_silu_noshift` and says what the two SiLU variants do. No new options. |
| `tests/test_nm.py` | New tests (below). `test_nm_duplicates_exact` and `test_nm_deterministic` now run all three methods. |

`nm_silu` and `nm_silu_noshift` share partners and kept channels. Only `α`, the shift and the SPPF drop differ. Dropped channels (`cos < t`) get no shift.

## New tests

| Test | What it checks |
|---|---|
| `test_affine_identity` (5 cases) | `silu_affine(1, 0, μ, σ)` gives `α = 1`, `δ = 0` to 1e-9. |
| `test_affine_monte_carlo` (3 seeds) | `α` and `δ` match a Monte Carlo fit with 10⁶ samples to 1e-3. Largest error seen: 2.2e-5. |
| `test_affine_beats_noshift` (3 seeds) | Monte Carlo MSE of `α g + δ` is at most that of `α_noshift g`. |
| `test_affine_degenerate` | `Var(g) = 0` gives `(S, 0)`. A negative BatchNorm scale gives the same fit as a positive one. |
| `test_shift_interior_exact` (2 cases, float64) | A plan removing one channel with factor 0 and shift `δ = 0.37` changes the consumer output at interior pixels by exactly the predicted constant (to 1e-10). Case 1: `model.22.cv2.0.1.conv`, a 3×3 conv with BatchNorm (output after BatchNorm, so the constant is `s_o δ Σ W`). Case 2: `model.22.cv2.0.2`, a 1×1 head conv with a bias. |
| `test_shift_checks` | `consumer_shift` with the wrong length, or a shift on the kept channel, raises. |
| `test_nm_silu_sppf_negative_alpha_dropped` | In the SPPF group of YOLOv8n, with `silu_affine` forced to `α = −0.5` no channel is merged, with `α = +0.5` all 10 are. `nm_silu_noshift` still merges all 10. |
| `test_noshift_unchanged` (both models) | `nm_silu_noshift` gives exactly the state dict of the M06b `nm_silu`, written out again in the test with `silu_alpha` and a zero shift. `nm_silu` differs. |
| `test_nm_duplicates_exact[nm_silu]` | An exact duplicate channel merges with output change below 1e-4, and its shift is below 1e-12. |
| `test_nm_deterministic` (3 methods) | Two calls give identical state dicts and reports. |
| `test_smoke_map_nm` (slow, GPU, both models) | Informational mAP, no threshold (table below). |

The Monte Carlo test uses stratified sampling: one uniform draw in each of 10⁶ equal strata, mapped through the normal quantile. With plain sampling, seed 0 (`μ = −1.38`, `σ = 0.33`, at the SiLU minimum, where `Var(g)` is tiny) has a standard error of about 1e-3 on `α`, and the test failed by noise (3e-3). Adaptive quadrature (`scipy.integrate.quad`) agrees with `silu_affine` to 1e-15 on that case, so the error was in the Monte Carlo estimate, not in the quadrature.

## Smoke numbers (informational)

mAP50-95 on `smoke32` (32 images), `p = 0.3`, `repair="none"`, `t = 0.1`. "Merged" is the number of removed channels that were compensated.

| Model | Region | Original | `nm_silu` | `nm_silu_noshift` | `nm_vanilla` | Merged (`nm_silu` / noshift / vanilla) |
|---|---|---:|---:|---:|---:|---|
| YOLOv8n | head | 0.430 | 0.076 | 0.058 | 0.175 | 242 / 242 / 242 |
| YOLOv8n | all | 0.430 | 0.000 | 0.000 | 0.000 | 1392 / 1411 / 1395 |
| YOLO11n | head | 0.457 | 0.125 | 0.027 | 0.172 | 253 / 252 / 252 |
| YOLO11n | all | 0.457 | 0.000 | 0.000 | 0.000 | 1441 / 1439 / 1436 |

Takeaway: the intercept fixes much of the gap to `nm_vanilla` (YOLO11n head: 0.027 to 0.125), but `nm_vanilla` is still best in the head of the smoke models. Region `all` without repair destroys every method, as in M06b. "Merged" differs between methods in region `all` because earlier groups change the weights later groups see. The trained block T models were not tested here (parent's check).

## Open issues

1. **Residual groups get the mean `δ`, as fixed in the prompt, but the exact constant is a sum.** In a residual group (for example `model.2` in YOLOv8n: producers `model.2.cv1.conv` and `model.2.m.0.cv2.conv`), a consumer copy reads a partial sum of producer outputs. `model.2.m.0.cv1.conv` reads only the first producer, and `model.2.cv2.conv` reads one copy of each partial sum. The exact constant for a copy is the sum of `δ` over the producers feeding it, not the mean. The same holds for `α` (M06b). This applies to backbone and neck C2f/C3k2 blocks with a shortcut, not to the head.
2. **Depthwise producers (YOLO11n head `cv3`).** The consumer reads only the depthwise conv's output, but `α` and `δ` are averaged over the 1×1 conv and the depthwise conv. Same as M06b.
3. **Border pixels.** Consumers with a 3×3 kernel zero-pad their input, so the shift is too large by the padded part at the 1-pixel border. Accepted (prompt).
4. **Why `nm_vanilla` still wins in the head is not studied here.** One guess: the fit assumes `y_r = S y_q + B` exactly, but partners have a median cosine of only 0.2 to 0.3. The least-squares `α` then shrinks the merged signal toward its mean, which may hurt more than vanilla's overshoot. Worth a check on the trained models before the main runs.
5. **Untracked file not from this session.** `docs/modules/M08b-2_prompt.md` appeared during the work (another session). I did not commit or touch it, so `git status --short` shows it.

## Acceptance output

Smoke model: `$NM_DATA_ROOT/runs/smoke/smoke-yolov8n/weights/last.pt`. Output went to the session scratch folder (`<scratch>`). The GPU was running the block A queue at the same time. The smoke numbers above came from a run of the slow tests with `-s` (prints shown). The block below is the exact command without `-s`, as the parent runs it.

```
$ pixi run test
✨ Pixi task (test): pytest -q -m "not slow"
............................s........................................... [ 22%]
........................................................................ [ 44%]
........................................................................ [ 67%]
........................................................................ [ 89%]
..................................                                       [100%]
=============================== warnings summary ===============================
tests/test_compress_baselines.py: 9 warnings
tests/test_fold.py: 12 warnings
  ~/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/multiprocessing/popen_fork.py:66: DeprecationWarning: This process (pid=1185127) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
321 passed, 1 skipped, 96 deselected, 21 warnings in 259.88s (0:04:19)
# exit 0
```

```
$ pixi run pytest -q -m slow tests/test_nm.py tests/test_fold.py tests/test_designs.py tests/test_projection.py
....                                                                     [100%]
=============================== warnings summary ===============================
tests/test_nm.py: 56 warnings
tests/test_designs.py: 140 warnings
  ~/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/multiprocessing/popen_fork.py:66: DeprecationWarning: This process (pid=1189752) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
4 passed, 66 deselected, 196 warnings in 94.30s (0:01:34)
# exit 0
```

```
$ pixi run pytest -q tests/test_compress_groups.py tests/test_compress_engine.py tests/test_compress_baselines.py
.............s........................                                   [100%]
=============================== warnings summary ===============================
tests/test_compress_engine.py::test_shapes_kept[yolov8n]
tests/test_compress_engine.py::test_shapes_kept[yolo11n]
  ~/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/site-packages/ultralytics/utils/export/engine.py:118: DeprecationWarning: You are using the legacy TorchScript-based ONNX export. Starting in PyTorch 2.9, the new torch.export-based ONNX exporter has become the default. Learn more about the new export logic: https://docs.pytorch.org/docs/stable/onnx_export.html. For exporting control flow: https://pytorch.org/tutorials/beginner/onnx/export_control_flow_model_to_onnx_tutorial.html
    torch.onnx.export(

tests/test_compress_engine.py::test_shapes_kept[yolov8n]
tests/test_compress_engine.py::test_shapes_kept[yolo11n]
  ~/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/site-packages/torch/onnx/_internal/torchscript_exporter/utils.py:218: DeprecationWarning: The feature will be removed. Please remove usage of this function
    setup_onnx_logging(verbose) as log_ctx,

tests/test_compress_engine.py::test_shapes_kept[yolov8n]
tests/test_compress_engine.py::test_shapes_kept[yolo11n]
  ~/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/site-packages/ultralytics/nn/modules/head.py:222: TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
    if self.dynamic or self.shape != shape:

tests/test_compress_engine.py: 8 warnings
tests/test_compress_baselines.py: 13 warnings
  ~/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/multiprocessing/popen_fork.py:66: DeprecationWarning: This process (pid=1188764) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
37 passed, 1 skipped, 27 warnings in 33.68s
# exit 0
```

```
$ pixi run python scripts/compress.py --model <smoke yolov8n last.pt> --method nm_silu --p 0.3 --repair none --out <scratch>/fix1_check.pt
method nm_silu  p 0.3  repair none  region all
params 3,142,620 -> 1,561,569 (0.497)
channels removed 0.296 of the merged groups
groups compressed 58, skipped 0
wall 0.9 s
Wrote <scratch>/fix1_check.pt and fix1_check.pt.json.
# exit 0
```

```
$ pixi run lint
✨ Pixi task (lint): ruff check src tests scripts
All checks passed!
# exit 0
```

```
$ git status --short
?? docs/modules/M08b-2_prompt.md
```

(Only the untracked file from another session, see open issue 5.)
