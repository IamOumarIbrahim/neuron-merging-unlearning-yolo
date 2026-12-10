# M06b report: Fold, NM-SiLU, group-size designs, projection report

## What was built

| File | Content |
|---|---|
| `src/nmu/compress/fold.py` | `fold`: features, k-means clusters, merged producers, Fold-AR factor (`ar_factor`). |
| `src/nmu/compress/nm.py` | `nm_silu` and `nm_vanilla`: kept channels by norm, partner rule, `silu_alpha` (64-node Gauss–Hermite). |
| `src/nmu/compress/designs.py` | G1 and G2: `keep_for`, `balanced_kmeans`, `greedy_groups`, `parse("G1:5")`. |
| `src/nmu/compress/analysis.py` | `projection_report`, `fold_clusters`, `removed_share`. |
| `src/nmu/compress/__init__.py` | Registers the three methods and the `ar` repair. New `merge_groups(net, ctx, on_plan)` (the old group loop of `compress`, now shared with the analysis). |
| `src/nmu/compress/engine.py` | One optional key in `producer_rows`: `write` (a mask). A row marked `False` is not written at all. |
| `scripts/compress.py` | New methods, `--repair ar`, `--t`, `--design G1:5`. |
| `scripts/projection_report.py` | `--ref --new --p --out [--seed] [--repair]`, writes the CSV. |
| `tests/test_fold.py`, `tests/test_nm.py`, `tests/test_designs.py`, `tests/test_projection.py` | 46 fast tests and 2 slow tests (end to end, one per model). `tests/compress_helpers.py` got shared helpers. |

## Changes to M06a code (all M06a tests still pass)

| Change | Why |
|---|---|
| `compress(..., t=None)`. `ctx` now also holds `method`, `repair` and `t`. | `nm` reads `t`. `fold` reads `repair` to apply the AR factor inside its plan. One `nm.plan` serves both NM methods through `ctx["method"]`. |
| `repair="ar"` registered (its own step does nothing). Allowed only with `fold`, else `ValueError`. | Fold-AR lives in the plan. |
| `group_design` checked and allowed only with `fold`. With a design, the design sets `k` and the `keep_count(n, p) >= n` skip does not apply. | G1 ignores `p`. |
| Report: per merged group `cluster_sizes` (size → count), `removed_share` (`(n − k) / n`), `merged` (channels merged into another). Top level: `removed_share` over the merged groups, and `t` when given. | Prompt: cluster sizes, design, share reached. |
| Engine: `producer_rows[conv]["write"]` mask. | Clusters of one channel (and the untouched channels of G2) stay bit-identical. Without it, `W_f / s` with `s` recomputed changes the last bit. |

## How each method maps to the papers

**Fold (Wang et al. 2025, Sec. 3.1 and 3.2).** The paper clusters the rows of `W_tot = [Σn W_l | diag(Σs) | W_{l+1}^T]` with k-means and uses the cluster mean (Sec. 3.1, the decomposition used with approximate REPAIR). Our feature row is the same: for every producer the normalised weights `w̃_i = W_i / σ_i` and `γ_i`, then the consumer columns (every copy). k-means is `KMeans(k, n_init=10, random_state=seed)`, run with one thread so the result does not depend on the machine. The merged producer is the mean of `w̃`, `m̃`, `γ`, `β`, written with running variance `1 − eps`, so `σ = 1`. Consumers sum the members' columns, which is `W_{l+1} U` in the paper's notation (`C^T` applied to the next layer). Fold-AR multiplies the merged normalised map `z_c = w̃_c x − m̃_c` by `N_c / sqrt(N_c + (N_c² − N_c) E[c])`, with `E[c]` the mean pairwise cosine of the members' `w̃` rows: the paper's data-free estimate (uncorrelated inputs). It is computed per producer. A cluster of one gets factor exactly 1 and is not rewritten.

Deviations: (1) `N_c + (N_c² − N_c) E[c]` equals `|Σ unit rows|²`, which is 0 if the rows cancel. The paper has no guard. We floor it at 1, so the factor is at most `N_c`. k-means never produced such a cluster in our checks, so this only protects against a crash or an inf. (2) A convolution bias (none in YOLO) is folded into `m̃ = (μ − c) / σ`. (3) Clusters depend on earlier groups, as in the engine: a convolution merged with the AR factor can be a consumer of a later group, so Fold-AR and Fold-none can give different clusters in later groups (in the smoke YOLOv8n at `p = 0.5`, from the fifth group on). Fold-calib and Fold-none give identical clusters.

**NM-SiLU and NM-vanilla (Kim et al. 2020, Sec. 3.3, Eq. 8, Algorithm 3).** Kept channels: the `k` largest L2 norms of the BN-folded weights `a_i`, concatenated over producers (the paper's `l2-norm` criterion, applied after BN folding). Eq. 8 written with folded weights is exact: if `a_r = S a_q` then `y_r = S y_q + B` with `S = |a_r| / |a_q|` and `B = b_r − S b_q`. Algorithm 3 is followed: distance `λ (1 − cos) + (1 − λ) |B| / S`, the bias term divided by its maximum over the kept channels, `λ = 0.8`, partner = smallest distance, compensate if `cos ≥ t` (default 0.1). With several producers, `|B|` is the mean over producers. `nm_vanilla` uses `α = S`. `nm_silu` uses `α = E[SiLU(S z + B) SiLU(z)] / E[SiLU(z)²]`, `z ~ N(β_q, γ_q²)`, by 64-node Gauss–Hermite quadrature, `|γ|` as the standard deviation, mean over producers. The producers are not changed.

Edge cases (no paper rule): a removed channel with `a_r = 0` has `S = 0` and an infinite bias distance. Its cosine is 0, so with `t > 0` it is dropped. If `E[SiLU(z)²] = 0` (`β_q = γ_q = 0`), `silu_alpha` returns `S`. Ties in the distance go to the lower kept index.

**G1 and G2 (spec Section 13).** As in the prompt. G1: `k = max(8, ceil(n / g))`, balanced k-means with `q` normal slots plus one penalised extra slot per cluster, k-means++ start, up to 20 rounds of `linear_sum_assignment` and centroid update (it stops early at a fixed point, which gives the same result). G2: greedy groups on the Fold features. One addition: `m = floor(p n / (g − 1))` is also capped at `floor(n / g)` (the groups must fit) and at `floor((n − 8) / (g − 1))` (width floor of 8). Without the cap, `n = 64`, `p = 0.7`, `g = 2` asks for 44 pairs in 64 channels. The cap never changes the prompt's test cases. G2 at `p = 0.3`, `g = 5` reaches a removed share of 0.275 (the floor rounds down).

**Projection report (spec Section 9.8, H3.3).** `fold_clusters` runs the real `fold` merge loop (`merge_groups`, same order, same working copy) and records the clusters, so the clusters are exactly those of `compress(model, "fold", p, repair, seed)`. `projection_report` takes an optional `repair` (default `"none"`, the same clusters as `"calib"`). Groups that Fold skips are listed with `k = n` and removed share 0 (or NaN when `Δ = 0`), so a `|Δ|²`-weighted sum over all rows gives the whole-model share. The script prints that weighted share.

## Exactness and checks

| Check | Result |
|---|---|
| Duplicate channel in a head group (`model.22.cv2.0.0.conv`, n = 64, float64), merged with `k = n − 1` | Output change 1.1e-13 for Fold-AR, Fold-none, NM-SiLU and NM-vanilla. Dropping the copy without compensation: 5.85. |
| `p = 0` | State dict identical to the converted model, both models. |
| Clusters of one channel with Fold-AR | Every weight and BatchNorm value bit-identical (over 100 channels checked per model). |
| Fold-AR with every data loader, image reader and `DataLoader.__iter__` patched to raise | Works. Fold-calib with the same patches fails, as it should. |
| Same seed twice | Identical state dicts (Fold, NM, G1, G2). k-means runs with one thread. |
| `silu_alpha` | `S = 1, B = 0` gives 1 to 1e-9. Matches Monte Carlo (10⁶ samples) to 1e-3. Negative `γ` gives the same value as `|γ|`. |
| Variance after BatchNorm, smoke YOLOv8n, `p = 0.5`, 64 validation images (ratio merged / original, per merged producer) | Fold-AR: median 0.70, mean `|log ratio|` 0.61. Fold-none: median 0.029, mean `|log ratio|` 3.39. So Fold-none collapses the variance, as Wang et al. report, and AR fixes most of it. |

How the duplicate test makes a true duplicate for Fold: the copy gets the same producer rows **and** the same outgoing weights. Fold clusters on both, so a producer-only copy is not a duplicate in Fold's feature space. Merging stays exact because the merged channel's outgoing weights are the sum of both columns.

## Things the parent should know

1. **Merging without recovery also wrecks the smoke YOLOv8n, but Fold is the best of the three in the head.** mAP50-95 on `smoke32` (original 0.430):

| Setting | Fold-AR | Fold-none | Fold-calib | NM-SiLU | NM-vanilla | BN-scale |
|---|---:|---:|---:|---:|---:|---:|
| `p = 0.1`, all regions | 0.003 | 0.005 | 0.045 | 0.000 | | 0.000 |
| `p = 0.3`, head only | 0.272 | 0.287 | | 0.058 | 0.175 | 0.110 |

Blank cells were not run. The exactness tests pass, so I read this as the same finding as M06a point 1: these models have no redundant channels, and errors add up over 58 groups. The recovery fine-tune will matter for every method.

2. **NM-SiLU can be worse than NM-vanilla.** The formula has no intercept. Partners are barely similar (median cosine 0.20 to 0.30 by region), so `B` is often large, and the least-squares `α` without an intercept puts the constant part of `SiLU(S z + B)` onto `SiLU(z)`. On the smoke YOLOv8n at `p = 0.3`, `α / S` has 10/50/90 % quantiles of about 0.5, 1.1 and 1.8. In the head, NM-SiLU gives 0.058 against 0.175 for NM-vanilla. I implemented the formula as fixed in the prompt. A variant with an intercept (fit `α` by covariance and move the constant into the consumer's BatchNorm mean) may be worth a decision by the team. With `t = 0.3` far fewer channels are compensated (349 of 1462 in YOLOv8n, against 1411 at `t = 0.1`).

3. **Fold-AR and Fold-none can give different clusters** after the first few groups (see Fold above). `projection_report` therefore takes `repair` (default `none`, the same clusters as Fold-calib). Pass `repair="ar"` for Fold-AR runs.

4. **G2 caps `m`** so that the groups fit and 8 channels remain. At `p = 0.3`, `g = 5` the removed share is 0.275 instead of 0.3.

5. **Test-first step skipped.** As in M06a, the code came first (after reading the papers and small probes), then the tests. Every test was then run and passes.

## Acceptance output

The smoke model used: `$NM_DATA_ROOT/runs/smoke/smoke-yolov8n/weights/last.pt`. Output went to the session scratch folder (`<scratch>`). The GPU was running the block A queue at the same time.

```
$ pixi run test
✨ Pixi task (test): pytest -q -m "not slow"
............................s........................................... [ 23%]
........................................................................ [ 47%]
........................................................................ [ 71%]
........................................................................ [ 95%]
..............                                                           [100%]
=============================== warnings summary ===============================
tests/test_compress_baselines.py: 9 warnings
tests/test_fold.py: 12 warnings
  /home/oumar/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/multiprocessing/popen_fork.py:66: DeprecationWarning: This process (pid=1137426) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
301 passed, 1 skipped, 94 deselected, 21 warnings in 255.49s (0:04:15)
(exit 0)

$ pixi run pytest -q -m slow tests/test_fold.py tests/test_nm.py tests/test_designs.py tests/test_projection.py
..                                                                       [100%]
=============================== warnings summary ===============================
tests/test_designs.py: 140 warnings
  /home/oumar/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/multiprocessing/popen_fork.py:66: DeprecationWarning: This process (pid=1140019) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
2 passed, 46 deselected, 140 warnings in 75.69s (0:01:15)
(exit 0)

$ pixi run pytest -q tests/test_compress_groups.py tests/test_compress_engine.py tests/test_compress_baselines.py
.............s........................                                   [100%]
=============================== warnings summary ===============================
tests/test_compress_engine.py::test_shapes_kept[yolov8n]
tests/test_compress_engine.py::test_shapes_kept[yolo11n]
  /home/oumar/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/site-packages/ultralytics/utils/export/engine.py:118: DeprecationWarning: You are using the legacy TorchScript-based ONNX export. Starting in PyTorch 2.9, the new torch.export-based ONNX exporter has become the default. Learn more about the new export logic: https://docs.pytorch.org/docs/stable/onnx_export.html. For exporting control flow: https://pytorch.org/tutorials/beginner/onnx/export_control_flow_model_to_onnx_tutorial.html
    torch.onnx.export(

tests/test_compress_engine.py::test_shapes_kept[yolov8n]
tests/test_compress_engine.py::test_shapes_kept[yolo11n]
  /home/oumar/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/site-packages/torch/onnx/_internal/torchscript_exporter/utils.py:218: DeprecationWarning: The feature will be removed. Please remove usage of this function
    setup_onnx_logging(verbose) as log_ctx,

tests/test_compress_engine.py::test_shapes_kept[yolov8n]
tests/test_compress_engine.py::test_shapes_kept[yolo11n]
  /home/oumar/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/site-packages/ultralytics/nn/modules/head.py:222: TracerWarning: Converting a tensor to a Python boolean might cause the trace to be incorrect. We can't record the data flow of Python values, so this value will be treated as a constant in the future. This means that the trace might not generalize to other inputs!
    if self.dynamic or self.shape != shape:

tests/test_compress_engine.py: 8 warnings
tests/test_compress_baselines.py: 13 warnings
  /home/oumar/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/multiprocessing/popen_fork.py:66: DeprecationWarning: This process (pid=1141285) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
37 passed, 1 skipped, 27 warnings in 37.65s
(exit 0)

$ pixi run python scripts/compress.py --model <smoke yolov8n last.pt> --method fold --p 0.3 --repair ar --out <scratch>/m06b_check.pt
method fold  p 0.3  repair ar  region all
params 3,142,620 -> 1,561,569 (0.497)
channels removed 0.296 of the merged groups
groups compressed 58, skipped 0
wall 8.7 s
Wrote <scratch>/m06b_check.pt and m06b_check.pt.json.
(exit 0)

$ pixi run lint
✨ Pixi task (lint): ruff check src tests scripts
All checks passed!
(exit 0)

$ git status --short
(exit 0)

```

The skipped fast test is `test_duplicate_merge_exact[yolov8n-depthwise]` from M06a (YOLOv8 has no depthwise layer). The empty `git status --short` was taken before this report was written. The slow end-to-end test ran 6 settings per model (Fold-AR, Fold-calib, NM-SiLU, NM-vanilla at `p = 0.3`, Fold G1 `g = 2`, Fold G2 `g = 5`): every `test_map` is finite and every file reloads with `YOLO()`.

## Open issues

- NM-SiLU without an intercept (point 2 above): a team decision.
- Fold features are not standardised: `w̃`, `γ` and the outgoing weights enter k-means on their own scales, as the paper and the prompt say. Large normalised weights (small running variance) dominate the distance.
- The two papers' recommended settings were tuned on ReLU classifiers. `t` stays a grid value (0.1, 0.3) for the parent's sweep.
- Fold of the SPPF group is approximate even for identical members (max pooling), as the spec says. Not tested beyond the M06a engine tests.
