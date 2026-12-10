Before you paste this prompt, type these two commands in the new session:

```
/model opus
/effort max
```

---

# M06b: merging methods (Fold and NM-SiLU), group-size designs, projection report

You are a **child session**. You build one module, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## The project in 5 lines

1. Study: remove the effect of wrong class labels from trained YOLO detectors (unlearning), and shrink them by merging similar channels (neuron merging).
2. Data: PASCAL VOC. Models: Ultralytics YOLOv8n and YOLO11n (they use the SiLU activation, not ReLU). One RTX 4060 GPU (8 GB), which may be running a training queue while you work.
3. Three questions: how close cheap unlearning gets to retraining; whether to unlearn or merge first; whether merging brings the wrong labels back.
4. Design: `docs/STUDY_SPEC.md` (read Sections 9.4, 9.6, 9.8 and 13 carefully). Plan: `docs/PLAN.md` (Sections 3.1 and 9). Status: `docs/PROGRESS.md`.
5. Repository: `~/Code/Research/NeuronMerging`, public on GitHub as `neuron-merging-unlearning-yolo`, branch `main`.

## What already exists (module M06a)

Read `docs/modules/M06a_report.md` first. In short:

- `nmu.compress.convert.to_split_free(model)`, `nmu.compress.groups.build_groups(model) -> list[ChannelGroup]` (producers, consumers, index maps, region).
- `nmu.compress.engine.MergePlan` (`keep`, `members`, `producer_rows`, `consumer_coef`) and `apply_plan(model, group, plan)`: it writes the kept channels' new incoming rows into the producers, adds `coef × outgoing weights` of each member into the kept channel's consumer columns, and removes the extra channels.
- `nmu.compress.compress(model, method, p, repair, calib_ids, region, group_design, seed) -> (model, report)` with `bn_prune`, `int8`, `int4`. New methods register through `nmu.compress.register(name, plan_fn)`.
- `repair.recalibrate_bn`, `io.save_model`, `io.load_model`, `recover.recover`, `scripts/compress.py`.
- Width floor `k = max(8, ceil((1 − p) n))`, groups with `n ≤ 8` skipped, protected layers excluded, every result in FP32.

**The M06a interface as built (use it, the sketch below this section is older):**

- A plan method is `plan_fn(model, group, k, ctx) -> MergePlan | None`, registered with `nmu.compress.register(name, plan_fn)`. `compress` calls it once per group, in group order, on the working copy that earlier groups already changed. `ctx` holds `p`, `seed`, `group_design`, `region`, `calib_ids`. `None` skips the group. A repair variant is added with `nmu.compress.register_repair(name, fn)`.
- `MergePlan.producer_rows` is keyed by the producer convolution's module name: `{"weight": Tensor[k, in/groups, kh, kw], "bias": Tensor[k], "bn": {"weight", "bias", "running_var"}}`. `weight` and `bias` are the BN-folded rows `a` and `b`. The optional `bn` values are set first. The engine then stores the convolution weight as `a / s` (`s = γ / sqrt(var + eps)`) and solves for the running mean, so the folded map is exactly the one given. `nmu.compress.engine.folded_affine(conv, bn)` gives the current folded rows. So the Fold merged producer below is passed as `bn = {"weight": γ_c, "bias": β_c, "running_var": 1 − eps}`, `weight = γ_c · w̃_c`, `bias = β_c − γ_c · m̃_c` (then `σ = 1`, the stored row is `w̃_c` and the solved running mean is `m̃_c`).
- `group.producers` holds `(name, kind, index_map)` with `kind` in `conv`, `dwconv`, `bn`. `group.consumers` holds `(name, index_map)`. `index_map[root]` lists the layer channels of one root channel (several copies for SPPF and concats). `group.bn_of(conv_name)` gives the BatchNorm of a producer convolution.
- Changes to `nmu.compress.compress` that you will need (allowed, keep every M06a test passing, say so in your report): pass method options such as `t` into `ctx` (for example `compress(..., t=0.1)`), pass `repair` into `ctx` so `fold` can apply the AR factor inside its plan (register `ar` as a repair whose own step does nothing), and let a `group_design` decide `k` itself (G1 ignores `p`, so `compress` must not skip a group because `keep_count(n, p) >= n` when a design is given).
- Exactness tests run in float64. In float32 the decoded boxes differ by up to 4e-4 pixels from convolution algorithm choice alone (M06a report, point 2).
- BN-scale pruning without recovery collapses the smoke models (M06a report, point 1, confirmed by the parent: the engine equals masking to 1e-12). Do not treat a low `test_map` of a merged smoke model without recovery as a bug by itself. Use exactness tests to find bugs.

**The run queue runs jobs from this working tree** (block A, unlearning and evaluation, for about 3 days). Each job imports the code on disk. So never edit files that running jobs use: `src/nmu/eval/`, `src/nmu/unlearn/`, `src/nmu/train.py`, `src/nmu/runlog.py`, `src/nmu/queue/`, `src/nmu/pipelines/`, `src/nmu/paths.py`, `src/nmu/flips.py`, `src/nmu/views.py`, `src/nmu/data/`, and the scripts `train.py`, `evaluate.py`, `unlearn.py`, `unlearn_tune.py`, `pipeline_eval.py`, `jobqueue.py`. Work only in `src/nmu/compress/`, `scripts/compress.py`, `scripts/projection_report.py` and test files. If you need a change elsewhere, ask the parent session first. Never change `pixi.toml` or `pixi.lock` (scikit-learn, scipy and pandas are already installed: check with `pixi run python -c "import sklearn, scipy, pandas"`).

Read the two source papers yourself, from arXiv (download to a temporary folder, never into the repository):

- Model folding: Wang, Šikić, Thiele, Saukh, ICLR 2025, arXiv 2502.10216, Sections 3.1 and 3.2.
- Neuron Merging: Kim, Kim, Park, Jeon, NeurIPS 2020, arXiv 2010.13160, Section 3.3, Eq. 8 and Algorithm 3.

## Your task

Add the merging methods of spec Section 9.4 on top of M06a: `fold` (with three repair options), `nm_silu` and `nm_vanilla`, the two group-size designs of spec Section 13, and the projection report needed for hypothesis H3.3. This maths decides the merging results of the whole paper. Test it hard.

**Out of scope:** unlearning, statistics, running sweeps (the parent queues them), changes to M06a's engine (if you must change it, keep every M06a test passing and say so in your report).

## Fixed decisions (do not change)

**Notation per channel of a producer** (convolution plus BatchNorm): weights `W_i`, BatchNorm running mean `μ_i` and std `σ_i = sqrt(var_i + eps)`, scale `γ_i`, shift `β_i`. Normalised weights `w̃_i = W_i / σ_i` and normalised mean `m̃_i = μ_i / σ_i`. BN-folded weights `a_i = γ_i W_i / σ_i` and bias `b_i = β_i − γ_i μ_i / σ_i`. For a depthwise producer, `W_i` is its kernel.

### `fold` (model folding, M1 in the spec)

| Step | Rule |
|---|---|
| Features | One row per root channel: for every producer in the group, its `w̃_i` (flattened) and `γ_i`, then for every consumer the outgoing weights of that channel (flattened, all copies for SPPF). This is the Fold-AR feature set of Wang et al., Sec. 3.1. |
| Clustering | `sklearn.cluster.KMeans(n_clusters=k, n_init=10, random_state=seed)` on these rows (default design). Kept channel of a cluster = its lowest root index. |
| Merged producer | For each producer and cluster `c` with members `I_c` (size `N_c`): `w̃_c = mean(w̃_i)`, `m̃_c = mean(m̃_i)`, `γ_c = mean(γ_i)`, `β_c = mean(β_i)`. Write the convolution row `w̃_c`, and BatchNorm running mean `m̃_c`, running variance `1 − eps`, weight `γ_c`, bias `β_c`. |
| Consumers | Factor 1.0 for every member (sum the outgoing weights) |
| `repair="ar"` (Fold-AR, data-free) | Wang et al. Sec. 3.2: `E[c]` = mean pairwise cosine similarity of the members' `w̃_i` (for `N_c ≥ 2`). Multiply the merged row `w̃_c` and the merged mean `m̃_c` by `N_c / sqrt(N_c + (N_c² − N_c) · E[c])`. Do it per producer. No data is touched. |
| `repair="calib"` (Fold-calib) | The merge without the AR factor, then `recalibrate_bn` on the given retain images |
| `repair="none"` (Fold-naive) | The merge without the AR factor and without recalibration (ablation only) |

### `nm_silu` and `nm_vanilla` (Neuron Merging, M3 in the spec, adapted to SiLU)

| Step | Rule |
|---|---|
| Kept channels | The `k` root channels with the largest L2 norm of their BN-folded weights `a_i`, concatenated over all producers |
| Partner of a removed channel `r` | For every kept channel `q`: `cos` = cosine similarity of the concatenated `a_r` and `a_q`, `S = ‖a_r‖ / ‖a_q‖`, `B = b_r − S · b_q` (per producer, then the mean of `|B|` over producers). Bias distance = `|B| / S`, divided by its maximum over the kept channels. Distance = `λ (1 − cos) + (1 − λ) · bias distance` with `λ = 0.8`. Partner = the kept channel with the smallest distance. |
| Compensate or drop | If `cos ≥ t`, with `t` given (default 0.1, the value M3 uses for CNNs, and 0.3 as the other grid value), add `α × outgoing weights of r` to the partner's consumer columns. Otherwise drop `r` (factor 0). Producers of kept channels do not change (`producer_rows=None`). |
| `nm_vanilla` | `α = S` (the original ReLU rule) |
| `nm_silu` | `α = E[SiLU(S z + B) · SiLU(z)] / E[SiLU(z)²]` with `z ~ N(β_q, γ_q²)`, the distribution BatchNorm implies for the kept channel's pre-activation. Compute it by Gauss–Hermite quadrature with 64 nodes. For groups with several producers, use the mean `α` over producers. For ReLU with `B = 0` this equals `S`. |
| Repair | `none` or `calib`, as for `fold` |

### Group-size designs (`group_design` argument, `fold` only)

| Design | Rule |
|---|---|
| `{"type": "G1", "g": g}` (cliff curve) | `k = max(8, ceil(n / g))` clusters of balanced size. With `q = floor(n / k)`, each cluster has `q` normal slots plus one extra slot whose cost carries a penalty larger than any distance, so every cluster ends with `q` or `q + 1` members. Balanced k-means: k-means++ start (seed), then 20 rounds of (a) assignment by `scipy.optimize.linear_sum_assignment` on the cost matrix of squared distances from each channel to every slot, (b) centroid update. `p` is ignored. |
| `{"type": "G2", "g": g}` (fixed budget) | `m = floor(p · n / (g − 1))` groups of exactly `g` channels, all other channels untouched. Greedy, on the Fold features: while fewer than `m` groups exist, pick the unassigned channel whose `g − 1` nearest unassigned neighbours have the smallest summed squared distance, and make that group. If `m = 0`, skip the group and report it as infeasible. |

The report adds, per group: cluster sizes, the design, the removed share actually reached.

### Projection report (for H3.3)

`projection_report(model_ref, model_new, p: float, seed: int = 0) -> pandas.DataFrame`. Both models have the same unmerged architecture (for example the original model and its unlearned version). Cluster `model_new` exactly as `fold` would at this `p` and seed (default design). Then, for every group and producer: `Δ` = BN-folded weight rows `a` of `model_new` minus those of `model_ref` (n × d). `PΔ` = `Δ` with each row replaced by its cluster's mean row. Columns: `gid`, `region`, `producer`, `n`, `k`, `delta_norm2` (`‖Δ‖²`), `removed_share` (`1 − ‖PΔ‖² / ‖Δ‖²`, NaN if `‖Δ‖ = 0`), `ari` (adjusted Rand index between the clusterings of `model_ref` and `model_new`).

## Interfaces

- `nmu.compress.fold.plan(model, group, k, ctx) -> MergePlan`, registered as `fold` (reads `repair`, `seed` and `group_design` from `ctx`)
- `nmu.compress.nm.plan(model, group, k, ctx) -> MergePlan`, registered as `nm_silu` and `nm_vanilla` (reads `t` from `ctx`, default 0.1)
- `nmu.compress.nm.silu_alpha(S: float, B: float, mu: float, sigma: float) -> float`
- `nmu.compress.designs.balanced_kmeans(X, k, seed) -> np.ndarray`, `greedy_groups(X, g, m) -> list[list[int]]`
- `nmu.compress.analysis.projection_report(model_ref, model_new, p, seed=0) -> pandas.DataFrame`
- `scripts/compress.py` accepts the new methods, `--t`, and `--design G1:5` style options. `scripts/projection_report.py --ref PATH --new PATH --p P --out CSV`.

## Review focus (failure modes no one asked about, but a user will hit)

1. k-means puts channels from different halves of a split, or from different producers, into one cluster. That cannot happen if clustering is per group on root channels. Test that every cluster lies inside one group.
2. A cluster of size 1 gets the AR factor (it must be exactly 1, so the channel is unchanged), or `E[c]` is computed with a division by zero.
3. `silu_alpha` returns nonsense for a kept channel whose BatchNorm scale `γ` is tiny or negative. Use `|γ|` as the standard deviation and test a negative `γ`.
4. Two runs with the same seed give different merged models (k-means threads, set ordering). Results must be identical.
5. Fold-AR must stay data-free. A hidden call to a data loader would make the "data-free versus calibration" ablation meaningless.

## Tasks

### Task 1: Fold

**Files:** create `src/nmu/compress/fold.py`, `tests/test_fold.py`.

- [ ] Step 1: tests:
  - `test_fold_duplicates_exact`: in a single-producer head group of a COCO-pretrained YOLOv8n (converted), make channel `j` an exact copy of channel `i`. `fold` with `k = n − 1` on that group only merges them, and the output changes by less than 1e-4 with `repair="ar"` and with `repair="none"`.
  - `test_fold_p0_identity`: `p = 0` gives an identical model.
  - `test_ar_singletons_unchanged`: clusters of size 1 keep their weights exactly.
  - `test_ar_is_data_free`: with every data-loading function monkeypatched to raise, `compress(..., "fold", 0.3, "ar")` works.
  - `test_fold_deterministic`: two calls with seed 0 give identical state dicts.
  - `test_params_fall_with_p`: parameter counts strictly decrease over `p` = 0.1, 0.3, 0.5, 0.7 for both models.
  - `test_ar_fixes_variance` (`gpu`): on a smoke model and 64 validation images, at `p = 0.5`, the mean over merged producers of `|log(var_merged / var_original)|` of the pre-activations (after BatchNorm) is smaller with `repair="ar"` than with `repair="none"`.
  - `test_clusters_inside_groups`: every cluster's members belong to one group.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

### Task 2: NM-SiLU and NM-vanilla

**Files:** create `src/nmu/compress/nm.py`, `tests/test_nm.py`.

- [ ] Step 1: tests:
  - `test_alpha_identity`: `silu_alpha(1, 0, μ, σ) == 1` (to 1e-9) for 5 values of μ and σ.
  - `test_alpha_monte_carlo`: for 3 seeded random `(S, B, μ, σ)`, `silu_alpha` matches a Monte Carlo estimate with 10⁶ samples to 1e-3.
  - `test_alpha_negative_gamma`: a negative `γ` gives the same `α` as `|γ|`.
  - `test_nm_duplicates_exact`: as `test_fold_duplicates_exact`, for `nm_silu` and `nm_vanilla` (here `S = 1`, `B = 0`, so `α = 1`).
  - `test_nm_threshold`: with `t = 1.01` nothing is compensated, and the result equals plain pruning of the same kept channels (factor 0 for every removed channel).
  - `test_nm_deterministic`: identical results for two calls.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

### Task 3: group-size designs and the projection report

**Files:** create `src/nmu/compress/designs.py`, `src/nmu/compress/analysis.py`, `scripts/projection_report.py`, `tests/test_designs.py`, `tests/test_projection.py`.

- [ ] Step 1: tests:
  - `test_g1_sizes`: for `n = 64`, `g = 5`: `k = 13`, and every cluster has 4 or 5 members. For `n = 16`, `g = 50`: `k = 8`.
  - `test_g2_counts`: for `n = 64`, `p = 0.3`, `g = 5`: exactly `floor(19.2 / 4) = 4` groups of 5, all other channels untouched. For `g = 50`: infeasible and skipped.
  - `test_designs_deterministic`: identical outputs for the same seed.
  - `test_projection_constant_delta`: if `Δ` is the same for all members of each cluster, `removed_share == 0`.
  - `test_projection_zero_mean_delta`: if `Δ` sums to zero inside each cluster, `removed_share == 1`.
  - `test_projection_identical_models`: `delta_norm2 == 0` and `removed_share` is NaN everywhere.
  - `test_end_to_end` (`slow`, `gpu`): on a smoke YOLOv8n and YOLO11n, `fold` (ar, calib), `nm_silu` and `nm_vanilla` at `p = 0.3`, plus `fold` with G1 `g = 2` and G2 `g = 5`, all give finite `test_map` on `smoke32` through `nmu.eval.evaluate(..., parts=("test",))`, and all save and reload with `YOLO()`.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

## Acceptance tests (the parent re-runs exactly these)

From the repository root, after `export PATH=$HOME/.pixi/bin:$PATH`:

```bash
pixi run test
pixi run pytest -q -m slow tests/test_fold.py tests/test_nm.py tests/test_designs.py tests/test_projection.py
pixi run pytest -q tests/test_compress_groups.py tests/test_compress_engine.py tests/test_compress_baselines.py   # M06a still passes
pixi run python scripts/compress.py --model <smoke yolov8n last.pt> --method fold --p 0.3 --repair ar --out /tmp/m06b_check.pt
pixi run lint
git status --short          # must be empty
```

Replace `<smoke yolov8n last.pt>` with the real path of the M04 smoke run. Write that path into your report, not into a tracked file.

You are done only when every test passes. Run them all and paste the full output into your report.

## Rules

- Talk to the team lead in very simple English: short sentences, few numbers.
- Never read or touch `private/`. Download the two papers from arXiv yourself, into a temporary folder.
- Checkpoints and caches go under the data root. Never write the data-root path into a tracked file.
- The GPU is running the queue (block A, whose SSD jobs need about 3.7 GB). Keep your GPU tests small (batch 8 or less). Never stop, pause or add to the queue yourself.
- The parent session is named "NeuronMerging parent session". You may message it with a design question if you are blocked.
- Work on `main`. Commit locally. **Never push.**
- No "Co-Authored-By: Claude" or "Generated with Claude" lines.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged.
- If something needs `sudo`, a login or any manual step, stop and tell the team lead exactly what to do.

## Closing step

1. Write `docs/modules/M06b_report.md`: what you built, how each method maps to the papers (one paragraph each, with any deviation stated), the full output of every acceptance test, and open issues.
2. Commit it.
3. Do not message the parent session at the end. It is told automatically when your turn ends. End your final message with the last commit hash and whether every acceptance test passed. Do not end a turn while background tests still run.
4. Tell the team lead: "M06b is done. Go back to the parent session and say done."
