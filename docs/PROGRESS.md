# Progress

Read this file first after any restart. It says what is done, what is running, what comes next, and what is blocked.

Last update: 4 December 2026.

## Now

- **Phase:** 3 (build). Phase 1 and Phase 2 are done.
- **Running:** nothing on the GPU.
- **Next module:** M08 (run queue). Its child prompt is `docs/modules/M08_prompt.md`.
- **Waiting for:** the team to run the M08 child session, and the team's "yes" to start E0 and E1 on the GPU now.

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

## Next

1. M08: the team runs the child session. The parent checks it and pushes it.
2. E0 (speed test) and E1 (first clean model, epoch rule, partner map) can run now, before M08, after the team's "yes". Then the smoke test (E0) and the first training (E1).
3. M05, M07, M06a, M06b, M08b while block T trains.

## Module status

| Module | Status | Parent check | Pushed |
|---|---|---|---|
| M01 | done | passed, 4 Dec 2026 | yes |
| M02 | done | passed, 4 Dec 2026 | yes |
| M03 | done | passed, 4 Dec 2026 | yes |
| M04 | done | passed, 4 Dec 2026 | yes |
| M08 | prompt written | | |
| M05 to M07, M06a, M06b, M08b, M09 to M11 | not started (prompts drafted) | | |

## Experiment status

| Block | Status | GPU-hours used | Notes |
|---|---|---|---|
| E0 to E9 | not started | 0 | |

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
| 4 Dec 2026 | Partner map built at confidence 0.25 (`scripts/build_partner_map.py --conf 0.25`), not the Ultralytics validation default of 0.001, so only confident detections define the class pairs | Parent |

## Open questions for the team (not blocking now)

- Paper length: 6 pages for ATiGB, with full results in the repository? (Recommended: yes.)
- Author list, and the "specific author" that makes ATiGB free. Needed before the paper module.

## Problems

- The official ATiGB site has a broken certificate chain, so its page could not be read automatically. The dates were confirmed on the official EasyChair call instead. The page limit comes from the team's own notes and must be re-checked before writing.

## Results

None yet. Every number added here must come from a logged run.
