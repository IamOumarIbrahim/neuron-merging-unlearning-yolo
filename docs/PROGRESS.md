# Progress

Read this file first after any restart. It says what is done, what is running, what comes next, and what is blocked.

Last update: 10 December 2026.

## Now

- **Phase:** 3 (build) and 4 (experiments) in parallel.
- **Running:** block B (E5) in the run queue, as a systemd user service. Blocks T and A are done (0 failed). On 12 Dec 2026, 10:09 UTC the ratio rule of block B started. Check with `pixi run python scripts/jobqueue.py status` or `results/STATE.md`.
- **Queued:** blocks B, C, D and L (E5 to E8), 1,171 jobs, about 260 GPU-hours (estimate). Expected end: about 23 Dec 2026 (the spec timeline allows until 20 Jan 2027).
- **Building next:** nothing until the queue ends. Then M11b (results text, abstract, claims check). Meanwhile the parent watches the queue and commits `configs/experiments/ratios.yaml` after the ratio rule. The parent starts each child session itself, checks it and pushes it (team decision, 10 Dec 2026).
- **Results so far:** `pixi run python scripts/collect_results.py && pixi run python scripts/make_tables.py` rebuilds every table in `results/` from the finished runs. On 10 Dec 2026, 67 of 1,526 expected jobs were done, so every hypothesis is still `inconclusive`.

## Done

| Date | Item | Where |
|---|---|---|
| 4 Dec 2026 | Study specification, draft 2 (team answers recorded) | `docs/STUDY_SPEC.md` |
| 4 Dec 2026 | Plan with the final module list and shared interfaces | `docs/PLAN.md` |
| 4 Dec 2026 | Literature review on neuron merging (before this session) | `docs/literature-review/` |
| 4 Dec 2026 | Public GitHub repository created, first push of the docs | `main` |
| 4 Dec 2026 | M01 repository and environment: checked by the parent (all acceptance tests re-run and passed, weights download to the data disk confirmed), pushed | `main` at `cbad74f` |
| 4 Dec 2026 | Plan update: M06 split into M06a and M06b, new module M08b (experiment pipelines), shared interfaces made precise (views, FP32 weights, compress report) | `docs/PLAN.md` |
| 4 Dec 2026 | M02 VOC data and views: checked by the parent (all acceptance tests re-run and passed, three labels re-converted by hand and matched, links checked), pushed. Counts: training 14,896 images, validation 1,655, test 4,952. Boxes without difficult ones: 36,033, 4,025 and 12,032, which match the official VOC object counts. | `main` at `e5115d5` |
| 4 Dec 2026 | M03 bad-label generator: checked by the parent (all acceptance tests and the M02 view tests re-run and passed, release invariants re-checked by an independent script on all 57,867 bad-label rows), pushed. Uniform sets, retain sets and uniform controls are built. The class-confusion sets wait for the partner map (step E1). | `main` at `6ec395a` |
| 4 Dec 2026 | M04 training wrapper and run logs: checked by the parent (all acceptance tests re-run and passed, smoke runs reproduced to the last digit), pushed | `main` at `4bd1173` |
| 4 Dec 2026 | M08 run queue: first check failed (`scripts/queue.py` hid Python's `queue` module, so every training script failed to start; the parent's prompt chose that name). Fixed by M08 fix 1 (renamed to `scripts/jobqueue.py`, `results/STATE.md` ignored, new test that every script starts). Re-checked by the parent, pushed. | `main` at `a417b7f` |
| 4 Dec 2026 | E0 speed test, E1 first clean model and epoch rule, partner map, E2 all bad-label sets (see Results) | `results/throughput.csv`, `release/` |
| 10 Dec 2026 | M05 evaluation and metrics: the child ended before its closing step (no report). Checked by the parent (all acceptance tests re-run and passed, diff read), report written by the parent, pushed. | `main` at `80dfccd` |
| 10 Dec 2026 | M07 unlearning methods (FT, NegGrad+, SCRUB, SSD, tuning, scripts): checked by the parent (all acceptance tests and the M05 slow tests re-run and passed, diff read), pushed | `main` at `ee74b7d` |
| 10 Dec 2026 | M08b-1 block A jobs (286 jobs, `scripts/pipeline_eval.py`, `jobqueue.py add --dry-run`): checked by the parent (all acceptance tests re-run and passed, generator read), pushed. Block A added to the queue. | `main` at `e46a36c` |
| 10 Dec 2026 | M06a compression machinery (split-free C2f and C3k2, coupled channel groups, merge-plan engine, BN-scale pruning, INT8 and INT4, BatchNorm recalibration, save and load, recovery): checked by the parent (all acceptance tests re-run and passed). Extra parent check: a pruned model equals the original with the removed channels zeroed, to 1e-12, for both models. Pushed. | `main` at `38203d3` |
| 10 Dec 2026 | M06b merging methods (Fold with AR, calib and none repairs, NM-SiLU, NM-vanilla, G1 and G2 group-size designs, projection report): checked by the parent (all acceptance tests re-run and passed). Extra parent checks: Fold-none equals the full-size model with every cluster member set to the cluster mean (to 3e-5 on outputs of about 650, float32 rounding), and the NM-SiLU coefficient matches Monte Carlo to 1e-4. Pushed. | `main` at `5f75f19` |
| 10 Dec 2026 | M06b fix 1 (NM-SiLU with an intercept, the old fit kept as NM-SiLU-noshift): checked by the parent (all acceptance tests re-run and passed). Pushed. | `main` at `063142a` |
| 10 Dec 2026 | M08b-2 jobs for blocks B, C, D, L (canonical compressed-model IDs, pipeline steps and scripts, ratio rule): checked by the parent (all acceptance tests re-run and passed, dry runs added nothing). Pushed. Blocks B, C, D and L added to the queue. | `main` at `c09e8a3` |
| 10 Dec 2026 | M09 statistics and tables (`nmu.analysis`: read-only collection of every finished run, missing-job list, spec Section 12 statistics, Holm families, hierarchical bootstrap, relapse, headline and hypothesis tables, figure inputs): checked by the parent (all acceptance tests re-run and passed, read-only access and no data-root path checked). Pushed. | `main` at `518aceb` |
| 11 Dec 2026 | M10 figures in R (five figure scripts, shared theme following the team's figure rules, separate R pixi workspace in `figures/` so the queue's environment never changes): checked by the parent (all acceptance tests re-run and passed, fixture figures rendered and looked at). No real figure yet: every script skips while its results are missing. Pushed. | `main` at `2cb75c8` |
| 11 Dec 2026 | M11a paper skeleton (IEEEtran A4 project in `paper/`, every result number generated from `results/*.csv` by `scripts/paper_numbers.py`, writing and PDF checks in `scripts/paper_check.py`, 22 references each checked at the source, Introduction, Related Work, Method and Setup written): checked by the parent (all acceptance tests re-run and passed, every page looked at, 6 pages). Pushed. | `main` at `765b9ca` |
| 11 Dec 2026 | M10 fix 1 (the compression figure draws block B's recovery on the model's own training data, Fig. 1 caption fixed): checked by the parent (all acceptance tests re-run and passed, fixture figure looked at). Pushed. | `main` at `65ae4a3` |
| 10 Dec 2026 | Plan update: M08b split into M08b-1 (block A jobs) and M08b-2 (blocks B, C, D, L), so block A can follow block T on the GPU | `docs/PLAN.md` |

## Next

1. The queue runs block T, then A, then B, C, D and L by itself. The parent watches it, commits `configs/unlearn/*.yaml` after tuning and `configs/experiments/ratios.yaml` after the ratio rule, and fixes failed jobs.
2. After the queue: M11b (results text), each as a child session checked and pushed by the parent.

## Module status

| Module | Status | Parent check | Pushed |
|---|---|---|---|
| M01 | done | passed, 4 Dec 2026 | yes |
| M02 | done | passed, 4 Dec 2026 | yes |
| M03 | done | passed, 4 Dec 2026 | yes |
| M04 | done | passed, 4 Dec 2026 | yes |
| M08 | done (with fix 1) | passed, 4 Dec 2026 | yes |
| M05 | done (report by the parent) | passed, 10 Dec 2026 | yes |
| M07 | done | passed, 10 Dec 2026 | yes |
| M08b-1 | done | passed, 10 Dec 2026 | yes |
| M06a | done | passed, 10 Dec 2026 | yes |
| M06b | done (with fix 1) | passed, 10 Dec 2026 | yes |
| M08b-2 | done | passed, 10 Dec 2026 | yes |
| M09 | done | passed, 10 Dec 2026 | yes |
| M10 | done | passed, 11 Dec 2026 | yes |
| M11a | done | passed, 11 Dec 2026 | yes |
| M10 fix 1 | done | passed, 11 Dec 2026 | yes |
| M11b | not started (after the queue) | | |

## Experiment status

| Block | Status | GPU-hours used | Notes |
|---|---|---|---|
| E0 speed test | done | 0.3 | Steady state: YOLOv8n 94 s per epoch, YOLO11n 80 s (3-epoch test). Image cache off. |
| E1 first clean model | done | 2.8 | Epoch rule: keep 100 epochs. Partner map built. |
| E2 bad-label sets | done | 0 | 20 study sets and 10 control sets, all views built |
| E3 block T | done | 127.5 (wall time of the 68 trainings in `runs/T`, the E1 run of 100 epochs included). GPU energy 13.4 kWh. | 68 of 68, 0 failed |
| E4 block A | done (12 Dec 2026) | about 23 for the unlearning methods plus about 10 for evaluations and 16 tuning runs | 286 of 286, 0 failed. Tuned settings in `configs/unlearn/*.yaml`. |
| E5 to E8 blocks B, C, D, L | queued behind block A | 0 | 206 + 500 + 424 (78 more shared with B) + 42 jobs, about 58 + 131 + 70 + 1 GPU-hours (estimate). The ratio rule runs first and writes `configs/experiments/ratios.yaml`, which the parent commits. |
| E9 optional blocks | not started | 0 | |

## Decisions log

| Date | Decision | By |
|---|---|---|
| before 4 Dec 2026 | Paper order: side-by-side benchmark, then order of operations, then relapse | Team |
| before 4 Dec 2026 | Dataset PASCAL VOC. Models YOLOv8n and YOLO11n. Bad data = wrong class labels only. One RTX 4060 for the core. Submission window March to June 2027. Cross-layer merging out of scope. | Team |
| 4 Dec 2026 | Technical choices of the spec (07+12 split with a validation hold-out, image-level flips, data-driven class pairs, four unlearning methods, Fold and NM-SiLU, systemd user service with a wait for the data disk) | Parent session, open to correction |
| 4 Dec 2026 | Venue: ATiGB 2027, Danang, Vietnam, paper due 30 March 2027. Consequence: at most 6 pages with references (the earlier plan said 8–10). | Team |
| 4 Dec 2026 | GPU may run day and night for about 3 weeks | Team |
| 4 Dec 2026 | No edge device. Latency on the desktop CPU and GPU only. GPU energy is logged for every run (fits the venue's green theme). | Team, parent |
| 4 Dec 2026 | Public repository `neuron-merging-unlearning-yolo`. AGPL-3.0 for code (Ultralytics is AGPL-3.0), CC BY 4.0 for released label files. | Team |
| 4 Dec 2026 | Keep the Ultralytics default weight transfer: COCO class rows are copied into the VOC head by class name (14 of 20 classes). Same for every model. | Parent |
| 4 Dec 2026 | Short fine-tunes (recovery, FT unlearning) set `nbs` equal to the batch size (16) | Parent |
| 4 Dec 2026 | GPU energy is estimated from NVML power samples, because this GPU has no energy counter | Parent |
| 4 Dec 2026 | Epoch rule applied: keep 100 epochs (gap of 1.2 points on validation, above the 0.5 limit) | Rule in spec 9.1 |
| 4 Dec 2026 | Partner map kept at confidence 0.25 after a check at 0.001 (same problem, and it loses the natural aeroplane–bird pair). Six pairs are natural confusions, four are forced by the matching. Results will be split by natural and forced pairs. | Parent |
| 4 Dec 2026 | Block T may run as a systemd user service, about 5 days | Team |
| 10 Dec 2026 | The parent starts the child sessions itself, queues GPU blocks without asking first, and may download what the project needs. The team adds the author list by hand. | Team |
| 10 Dec 2026 | Split M08b into M08b-1 (block A) and M08b-2 (blocks B, C, D, L), to keep the GPU busy after block T | Team |
| 4 Dec 2026 | Partner map built at confidence 0.25 (`scripts/build_partner_map.py --conf 0.25`), not the Ultralytics validation default of 0.001, so only confident detections define the class pairs | Parent |
| 10 Dec 2026 | NM-SiLU gets an intercept: fit α·SiLU(z) + δ and move δ into the next layer. The version without δ becomes the ablation NM-SiLU-noshift (spec Section 9.4). | Team |
| 11 Dec 2026 | M11 split into M11a (skeleton, generated numbers, writing checks, method text, built now) and M11b (results text, abstract, claims check, after the queue). Every result number in the paper is generated from `results/*.csv`. | Parent session, open to correction |

## Open questions for the team (not blocking now)

- Paper length: 6 pages for ATiGB, with full results in the repository? (Recommended: yes.)
- Author list, and the "specific author" that makes ATiGB free. `paper/main.tex` has three placeholder author blocks marked `% TODO team: author`.
- To fit 6 pages, M11a left the side-by-side figure out of the paper (its numbers are in Table I), made Table I one column wide (mAP, BLP, time ratio), and cut 7 checked references. The repository keeps every figure. Please confirm, or name what to drop instead.

## Problems

- Fixed (M10 fix 1, 11 Dec 2026): the compression figure kept only recovery runs on the retain view, but block B recovers on each model's own training data, so its recovered series would have stayed empty. Cause: the parent's M10 prompt.
- Tuning (block A, 11 Dec 2026, `configs/unlearn/*.yaml`): SSD has a cliff in its grid. α = 10 dampens about 136,000 parameters and drops validation mAP50-95 to about 26 to 27 points, so it never qualifies. α = 50 dampens about 2,800 parameters and keeps mAP but forgets little (bad score 0.12 to 0.13 on class confusion, against 0.04 to 0.06 for the other three methods). For YOLO11n with uniform flips, no SSD setting stays within 1 point of the original, so the fallback rule took the best validation mAP (3.7 points below the original). The pre-registered grid stays as it is. The paper reports SSD as tuned by the protocol and names the cliff as a limitation. FT, NegGrad+ and SCRUB qualified in every model and flip type.
- Blocks B, C, D and L need about 260 GPU-hours, 2.5 times the spec plan (101). Causes: full evaluation takes 4 minutes, 200 unlearning runs on compressed models (block C, M→U), 262 recovery fine-tunes. NM-SiLU and BN-scale pruning use BatchNorm recalibration on 512 retain images (without it every method collapses). No cut: the timeline has room.
- One full evaluation of a model takes about 4 minutes, not the planned 2 (measured on 10 Dec 2026 while block T shared the GPU). Block A needs about 250 evaluations, so about 16 GPU-hours of evaluation instead of 10.
- NM-SiLU as specified (coefficient fit without an intercept) is worse than NM-vanilla. Parent check on the block T models (class-confusion 10%, seed 0), test mAP50-95 on the 32-image smoke view, no recovery fine-tune:

  | Model | Original | Head p = 0.3: NM-vanilla | NM-SiLU | Fold-AR | Fold-none | All p = 0.1: NM (both) | Fold-AR | Fold-none |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | YOLOv8n | 0.558 | 0.394 | 0.336 | 0.494 | 0.498 | 0.000 | 0.228 | 0.185 |
  | YOLO11n | 0.475 | 0.295 | 0.257 | 0.405 | 0.390 | 0.000 | 0.215 | 0.128 |

  Fix (team decision, 10 Dec 2026): fit with an intercept, and move the constant into the next layer (spec Section 9.4, M06b fix 1). The old version stays as the ablation NM-SiLU-noshift. Parent check after the fix, same models and images, p = 0.3 in head and neck, p = 0.1 for all:

  | Model | Setting | NM-vanilla | NM-SiLU | NM-SiLU-noshift | NM-SiLU, calib | NM-vanilla, calib |
  |---|---|---:|---:|---:|---:|---:|
  | YOLOv8n | head | 0.394 | 0.363 | 0.336 | 0.369 | 0.353 |
  | YOLOv8n | neck | 0.032 | 0.071 | 0.016 | 0.105 | 0.216 |
  | YOLOv8n | all | 0.000 | 0.001 | 0.000 | 0.098 | 0.077 |
  | YOLO11n | head | 0.295 | 0.226 | 0.257 | 0.236 | 0.261 |
  | YOLO11n | neck | 0.025 | 0.006 | 0.001 | 0.100 | 0.111 |
  | YOLO11n | all | 0.000 | 0.000 | 0.000 | 0.172 | 0.133 |

  No version wins everywhere. The block B ablation (with the recovery fine-tune) decides. Known limitation: in residual groups (C2f and C3k2 with a shortcut), α and δ are averaged over the producers, while the exact constant for a consumer is a sum over the producers that feed it.
- BN-scale pruning without a recovery fine-tune collapses the smoke models (mAP50-95 near 0 already at p = 0.05). The engine is exact, so this is the method: the models are not trained for sparsity. Expect this baseline to depend on the recovery fine-tune.
- SSD at its strongest grid setting removed most of the accuracy in a quick M07 check on one real model (300 general images, not 2,000). The tuning rule rejects settings that lose more than 1 point. Check the SSD tuning rows before the block A runs.
- The M05 child session ended before writing its report. The parent wrote it from its own check.
- The official ATiGB site has a broken certificate chain, so its page could not be read automatically. The dates were confirmed on the official EasyChair call instead. The page limit comes from the team's own notes and must be re-checked before writing.

## Results

Every number here comes from a logged run (`run_log.json`, `metrics.json` under the data root, or a CSV in `results/`).

**E0 speed test** (`results/throughput.csv`, 3 epochs on the full training split, batch 16, 640 px, no image cache):

| Model | Epoch 2 | Epoch 3 | Peak GPU memory |
|---|---|---|---|
| YOLOv8n | 125 s | 94 s | 2.7 GB |
| YOLO11n | 128 s | 80 s | 3.6 GB |

**E1 first clean model** (YOLOv8n, seed 0, validation split; runs `T-yolov8n-clean_s0-e100` and `-e50`):

| Epochs | Validation mAP50-95 | Validation mAP50 | Wall time | GPU energy |
|---|---|---|---|---|
| 100 | 0.608 | 0.792 | 1.83 h | 0.20 kWh |
| 50 | 0.596 | 0.775 | 0.98 h | 0.10 kWh |

In plain words: training is about twice as fast as planned, so the core experiments need about 11 days of GPU, not 20. 100 epochs stay, because 50 epochs lose 1.2 points.

**Partner map** (`release/partner_map.json`): aeroplane–bird, bicycle–motorbike, boat–train, bottle–diningtable, bus–car, cat–dog, chair–sofa, cow–horse, person–sheep, pottedplant–tvmonitor. At confidence 0.25 the clean model made 133 class confusions on the validation split (against 3,158 correct matches). Cat–dog (19) and chair–sofa (14) are the strongest pairs.

**Block T so far** (validation split, last epoch, mean over the seeds finished on 9 Dec 2026, 22:13 UTC, from `runs/T/*/metrics.json` under the data root). These are validation scores from the training logs, not final test scores.

| Model | Training data | 5% bad | 10% bad | 20% bad | Seeds |
|---|---|---|---|---|---|
| YOLOv8n | class-confusion labels | 0.599 | 0.590 | 0.576 | 3, 5, 3 |
| YOLOv8n | uniform labels | 0.597 | 0.591 | 0.579 | 3 |
| YOLOv8n | retraining (bad images removed) | 0.605 | 0.600 | running | 3, 5 |
| YOLO11n | class-confusion labels | 0.610 | 0.603 | 0.586 | 3, 5, 3 |
| YOLO11n | uniform labels | 0.612 | 0.607 | 0.596 | 3 |
| YOLO11n | retraining (bad images removed) | 0.618 | 0.611 | waiting | 3, 5 |

Clean YOLOv8n (seed 0 only): 0.608. The other clean models are still waiting. Seed spread (standard deviation): 0.0003 to 0.0044.

In plain words:
- More wrong labels cost more accuracy. For YOLOv8n, against the clean model: about 1 point at 5% and about 3 points at 20%.
- Retraining without the bad images gains back about 1 point at 10% (YOLOv8n 0.590 to 0.600, YOLO11n 0.603 to 0.611).
- YOLO11n is 1 to 2 points better than YOLOv8n in every setting.
- For YOLO11n, class-confusion labels hurt more than uniform labels. For YOLOv8n the two are about equal.

**Block A: unlearning against retraining** (test split, 12 Dec 2026, from `scripts/collect_results.py` and `scripts/make_tables.py` run on all finished runs). Headline setting: class confusion at 10%, 5 seeds. "Removed" is the share of the original model's extra BLP that the method takes away (0% = no change, 100% = retraining level).

| Model | Method | Test mAP50-95 gap to retraining (points) | BLP gap to retraining (points) | Removed | Memorization AUC | Time ratio |
|---|---|---:|---:|---:|---:|---:|
| YOLOv8n | FT | −1.3 | 5.5 | 44% | 0.73 | 0.10 |
| YOLOv8n | NegGrad+ | −1.0 | 4.7 | 52% | 0.75 | 0.11 |
| YOLOv8n | SCRUB | −1.2 | 6.3 | 35% | 0.74 | 0.07 |
| YOLOv8n | SSD | −1.7 | 10.3 | −5% | 0.74 | 0.01 |
| YOLO11n | FT | −1.5 | 5.2 | 37% | 0.70 | 0.09 |
| YOLO11n | NegGrad+ | −1.1 | 4.3 | 49% | 0.72 | 0.11 |
| YOLO11n | SCRUB | −1.3 | 6.0 | 28% | 0.71 | 0.08 |
| YOLO11n | SSD | −2.4 | 8.8 | −6% | 0.70 | 0.01 |

References: retraining BLP 2.7 (YOLOv8n) and 2.4 (YOLO11n), original BLP 12.4 and 10.7, retraining AUC 0.50, original AUC 0.76 and 0.73.

Pre-registered tests (Holm within the RQ1 family of 26):

- **H1.1 not supported.** No method is within ±1 point of retraining on test mAP50-95 at a tenth of its time. Every method loses 1 to 1.5 points (SSD more), and no TOST passes.
- **H1.2 not supported as a whole.** FT, SCRUB and SSD stay more than 2 BLP points above retraining (Holm-adjusted p 0.02 to 0.05). NegGrad+ stays 4.3 to 4.7 points above (95% interval lower ends 2.7 and 3.0), but its Holm-adjusted p is 0.11 and 0.15, so the "all components" rule fails.

In plain words:
- The three gradient methods remove 30 to 50% of the bad-label effect in a tenth of the retraining time, and cost about 1 point of test accuracy. None comes close to retraining.
- NegGrad+ is the best on both forgetting and accuracy. SSD does not forget at all at the tuned setting (see Problems).
- The memorization check barely moves (0.70 to 0.75 against 0.50 for retraining), so the forget images still look like training images.
- More FT epochs forget a little more (BLP gap 6.1, 6.3, 5.5, 4.9 points at 1, 2, 5, 10 epochs for YOLOv8n) and lose less accuracy after 5 epochs. Longer FT does not close the gap.
- The pattern is the same at 5% and 20% and for uniform flips. At 20% the gradient methods remove about 50 to 57% of the effect on class confusion.
