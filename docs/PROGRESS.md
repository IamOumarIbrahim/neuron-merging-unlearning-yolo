# Progress

Read this file first after any restart. It says what is done, what is running, what comes next, and what is blocked.

Last update: 4 December 2026.

## Now

- **Phase:** 3 (build) and 4 (experiments) in parallel.
- **Running:** block T (E3) in the run queue, as a systemd user service. 68 trainings, about 5 days (from 4 Dec 2026, evening). Check with `pixi run python scripts/jobqueue.py status` or `results/STATE.md`.
- **Next module:** M05 (evaluation and metrics). Its child prompt is `docs/modules/M05_prompt.md`.
- **Waiting for:** the team to run the next child session.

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

## Next

1. Block T trains (about 5 days). The parent watches it and reports.
2. Meanwhile: M05, M07, M06a, M06b, M08b (child sessions), each checked and pushed by the parent.
3. Then blocks A to D and L through M08b.

## Module status

| Module | Status | Parent check | Pushed |
|---|---|---|---|
| M01 | done | passed, 4 Dec 2026 | yes |
| M02 | done | passed, 4 Dec 2026 | yes |
| M03 | done | passed, 4 Dec 2026 | yes |
| M04 | done | passed, 4 Dec 2026 | yes |
| M08 | done (with fix 1) | passed, 4 Dec 2026 | yes |
| M05 to M07, M06a, M06b, M08b, M09 to M11 | not started (prompts drafted) | | |

## Experiment status

| Block | Status | GPU-hours used | Notes |
|---|---|---|---|
| E0 speed test | done | 0.3 | Steady state: YOLOv8n 94 s per epoch, YOLO11n 80 s (3-epoch test). Image cache off. |
| E1 first clean model | done | 2.8 | Epoch rule: keep 100 epochs. Partner map built. |
| E2 bad-label sets | done | 0 | 20 study sets and 10 control sets, all views built |
| E3 block T | running | | 68 jobs in the queue (1 already done in E1) |
| E4 to E9 | not started | 0 | |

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
| 4 Dec 2026 | Partner map built at confidence 0.25 (`scripts/build_partner_map.py --conf 0.25`), not the Ultralytics validation default of 0.001, so only confident detections define the class pairs | Parent |

## Open questions for the team (not blocking now)

- Paper length: 6 pages for ATiGB, with full results in the repository? (Recommended: yes.)
- Author list, and the "specific author" that makes ATiGB free. Needed before the paper module.

## Problems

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
