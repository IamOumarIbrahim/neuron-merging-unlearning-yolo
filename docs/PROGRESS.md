# Progress

Read this file first after any restart. It says what is done, what is running, what comes next, and what is blocked.

Last update: 4 December 2026.

## Now

- **Phase:** 3 (build). Phase 1 and Phase 2 are done.
- **Running:** nothing on the GPU.
- **Next module:** M01 (repository and environment). Its child prompt is `docs/modules/M01_prompt.md`.
- **Waiting for:** the team to run the M01 child session and say "done".

## Done

| Date | Item | Where |
|---|---|---|
| 4 Dec 2026 | Study specification, draft 2 (team answers recorded) | `docs/STUDY_SPEC.md` |
| 4 Dec 2026 | Plan with the final module list and shared interfaces | `docs/PLAN.md` |
| 4 Dec 2026 | Literature review on neuron merging (before this session) | `docs/literature-review/` |
| 4 Dec 2026 | Public GitHub repository created, first push of the docs | `main` |

## Next

1. M01: the team runs the child session. The parent checks it and pushes it.
2. M02, M03, M04, M08 in that order. Then the smoke test (E0) and the first training (E1).
3. M05, M06, M07 while block T trains.

## Module status

| Module | Status | Parent check | Pushed |
|---|---|---|---|
| M01 | prompt written | | |
| M02 to M11 | not started | | |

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

## Open questions for the team (not blocking now)

- Paper length: 6 pages for ATiGB, with full results in the repository? (Recommended: yes.)
- Author list, and the "specific author" that makes ATiGB free. Needed before the paper module.

## Problems

- The official ATiGB site has a broken certificate chain, so its page could not be read automatically. The dates were confirmed on the official EasyChair call instead. The page limit comes from the team's own notes and must be re-checked before writing.

## Results

None yet. Every number added here must come from a logged run.
