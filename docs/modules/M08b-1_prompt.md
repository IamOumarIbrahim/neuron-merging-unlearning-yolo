Before you paste this prompt, type these two commands in the new session:

```
/model opus
/effort high
```

---

# M08b-1: block A pipeline (unlearning jobs for the run queue)

You are a **child session**. You build one module, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## The project in 5 lines

1. Study: remove the effect of wrong class labels from trained YOLO detectors (unlearning), and shrink them by merging similar channels (neuron merging).
2. Data: PASCAL VOC. Models: Ultralytics YOLOv8n and YOLO11n. One RTX 4060 GPU (8 GB), running the training queue (block T) while you work.
3. Block A answers the first question: how close cheap unlearning gets to retraining.
4. Design: `docs/STUDY_SPEC.md` (read Sections 9.3, 10.2, 11, 13 and 14). Plan: `docs/PLAN.md` (Sections 3.1, 5 and 9). Status: `docs/PROGRESS.md`.
5. Repository: `~/Code/Research/NeuronMerging`, public on GitHub as `neuron-merging-unlearning-yolo`, branch `main`.

## What already exists

Read `docs/modules/M05_report.md`, `docs/modules/M07_report.md` and `docs/modules/M08_report.md` first.

- Block T trained models: `runs_dir()/T/T-<model>-<view>-e100/` with `weights/last.pt`, `DONE`, `run_log.json`, `metrics.json`. Views: `<type>_r<rate>_s<seed>` (original models, bad labels included), `retain_r<rate>_s<seed>` (retraining models), `clean_s<seed>`.
- M05: `nmu.eval.evaluate(model, flip_id, ref_model, parts, *, out_dir, batch, limit)`, `scripts/evaluate.py`.
- M07: `scripts/unlearn.py` and `scripts/unlearn_tune.py` (read their `--help` and `src/nmu/unlearn/jobs.py`). Unlearning runs write `ckpt_dir()/A/<run_id>/` with `DONE` written last. Tuning writes the method's section of the tracked file `configs/unlearn/<model>-<flip_type>.yaml` and keeps its runs under `ckpt_dir()/A/tune-.../`. Both refuse a training run without its `DONE` file. Both accept training run IDs for `--model` and `--ref`, and both exit at once with code 0 when their output is already complete. `--selected` reads `configs/unlearn/<model>-<flip_type>.yaml`, and `--hparams` overrides keys of the selected setting.
- M08: the run queue. `nmu.queue.store` (`Job`, `QueueStore`), `nmu.queue.blocks` (`BLOCKS` registry, `block_T`, `load_block`), `scripts/jobqueue.py add <block.yaml>`.

**The queue runner is running now, from the code it loaded at start.** It fills in only the placeholder `{views_dir}` in job commands. So every block A command must hold no data-root path and no new placeholder. Name models by run ID. The runner starts each job as a new process from the working tree, so new scripts you add are used by the jobs.

## Your task

Write the block A job generator, one evaluation wrapper for trained models, and the block file `configs/experiments/A.yaml`. Every job must be idempotent: when its output exists with a `DONE` marker, it exits at once with code 0.

**Out of scope:** blocks B, C, D, L (module M08b-2), starting or adding to the real queue (the parent does that after the team's "yes"), statistics, figures.

## Fixed decisions (do not change)

Flip sets of block A (20): for each type in {`confusion`, `uniform`}: rates 05, 10, 20 with seeds 0–2, plus `confusion_r10_s3` and `confusion_r10_s4`. Models: `yolov8n`, `yolo11n`.

| Job group | Count | Command | Depends on | Priority |
|---|---|---|---|---|
| Evaluate original models | 40 | `scripts/pipeline_eval.py --run-id T-<m>-<flip>-e100 --flip-id <flip> --ref-run T-<m>-retain_r<rate>_s<seed>-e100 --parts test,forget,control,agreement` | both training jobs | 6 |
| Evaluate retraining models | 40 (one per flip set, because the bad labels differ by type) | `scripts/pipeline_eval.py --run-id T-<m>-retain_r<rate>_s<seed>-e100 --flip-id <flip> --parts test,forget,control` | its training job | 6 |
| Evaluate clean models | 6 | `scripts/pipeline_eval.py --run-id T-<m>-clean_s<seed>-e100 --parts test` | its training job | 6 |
| Tuning | 16 (2 models × 2 types × 4 methods) | `scripts/unlearn_tune.py --model T-<m>-<type>_r10_s0-e100 --flip-id <type>_r10_s0 --method <method>` | the original and retraining training jobs of `<type>_r10_s0` | 6 |
| Unlearning runs | 160 (2 models × 20 flip sets × 4 methods) | `scripts/unlearn.py --model T-<m>-<flip>-e100 --flip-id <flip> --method <method> --selected --seed <seed> --run-id A-<m>-<flip>-<method>-sel --ref T-<m>-retain_r<rate>_s<seed>-e100` | its tuning job, both training jobs | 7 for `confusion_r10_s0`, 8 otherwise |
| FT budget ablation (spec 13) | 24 (2 models × seeds 0–2 × epochs 1, 2, 5, 10) | `scripts/unlearn.py ... --method ft --selected --hparams '{"epochs": E}' --run-id A-<m>-confusion_r10_s<seed>-ft-ep<E>` (the JSON is one list item of the job command, the queue runs no shell) | the FT tuning job of `<m>`, `confusion`, both training jobs | 9 |

Total: 286 jobs. Methods: `ft`, `neggrad_plus`, `scrub`, `ssd`. The seed of an unlearning run is the seed of its flip set. Block T priorities are 1 to 5, so block T always finishes first.

Job IDs: as the run IDs above, plus `A-<m>-<flip>-eval-orig`, `A-<m>-<flip>-eval-retrain`, `A-<m>-clean_s<seed>-eval`, `A-<m>-<type>-tune-<method>`. Estimated hours per job type, in `A.yaml` (not in code), from spec Section 14 and the M05 check: evaluation 0.07, tuning 1.0 (four settings plus their validation), unlearning run 0.3 (evaluation included), FT ablation run 0.3. The parent corrects them after the first real jobs.

`scripts/pipeline_eval.py` writes to `runs_dir()/T/<run id>/eval-<flip id>/` (or `eval-clean/`): `metrics.json`, `test_stats.npz`, `boxes.npz`, then `DONE` last. It resolves run IDs with `nmu.paths`, never from a path in the command.

## Interfaces

- `nmu.pipelines.blocks.block_A(cfg: dict) -> list[Job]`, reading `configs/experiments/A.yaml`. Register it as `"A"` in `nmu.queue.blocks.BLOCKS` without a circular import.
- `scripts/jobqueue.py add <block.yaml> --dry-run`: prints the number of jobs per group and the total estimated GPU-hours, and adds nothing. Add the flag if M08 has none.
- Dependencies on block T jobs use the block T job IDs (`T-<m>-<view>-e100`), which are already in the queue.

## Review focus (failure modes no one asked about, but a user will hit)

1. A command that works in a test but fails in the live runner, because it holds a path or a placeholder the old runner does not expand. Test that no command contains the data root, `/home`, `/run` or `{` other than `{views_dir}`.
2. An unlearning run that starts before its tuning job has written the selected setting. Dependencies must prevent it.
3. An evaluation killed halfway that leaves `metrics.json` without `DONE`. A rerun must redo it, not skip it.
4. The wrong reference model: originals use the retraining model of the same model, rate and seed. Test the pairing for every job.
5. SSD needs about 3.7 GB of GPU memory at batch 16. Block T jobs still train while you work, so GPU tests use small batches (8 or less) and `--limit`.
6. `configs/unlearn/*.yaml` is a tracked file written by queue jobs. Tests must write into a temporary folder, never into the repository.

## Tasks

### Task 1: generator and counts

**Files:** create `src/nmu/pipelines/__init__.py`, `src/nmu/pipelines/blocks.py`, `configs/experiments/A.yaml`, `tests/test_pipeline_blocks.py`. Change `src/nmu/queue/blocks.py` (registry only) and `scripts/jobqueue.py` (`--dry-run`).

- [ ] Step 1: tests: exact count per group and 286 in total, unique IDs, every dependency is a block A or block T job ID, the reference pairing, priorities, no forbidden text in any command (point 1 above), and `--dry-run` adds nothing to a temporary queue database.
- [ ] Step 2: run them and see them fail. Step 3: implement. Step 4: run them and see them pass. Step 5: commit.

### Task 2: evaluation wrapper and end-to-end runs

**Files:** create `scripts/pipeline_eval.py`, `tests/test_pipeline_eval.py`.

- [ ] Step 1: tests (marked `slow` and `gpu`, on the M04 smoke models, with `limit` small, in a temporary run folder):
  - `test_eval_done_and_skip`: the wrapper writes all files and `DONE`. A second call exits at once (count calls to `evaluate`).
  - `test_eval_killed`: `metrics.json` without `DONE` is redone.
  - `test_job_commands_run`: one job of each group, run through a temporary queue with the real runner, finishes with exit code 0 on smoke models (use tiny settings, for example 1 epoch and grid index 0).
- [ ] Step 2: run them and see them fail. Step 3: implement. Step 4: run them and see them pass. Step 5: commit.

## Acceptance tests (the parent re-runs exactly these)

```bash
pixi run test
pixi run pytest -q -m slow tests/test_pipeline_blocks.py tests/test_pipeline_eval.py
pixi run python scripts/jobqueue.py add configs/experiments/A.yaml --dry-run   # prints 286 jobs and the GPU-hours, adds nothing
pixi run python scripts/jobqueue.py status    # unchanged by the dry run
pixi run lint
git status --short          # must be empty
```

You are done only when every test passes. Run them all and paste the full output into your report.

## Rules

- Talk to the team lead in very simple English: short sentences, few numbers.
- Never read or touch `private/`.
- Outputs go under the data root. Never write the data-root path into a tracked file.
- The GPU runs the training queue. Keep GPU tests small. Never stop, pause or add jobs to the real queue. Use a temporary queue database in tests.
- Work on `main`. Commit locally. **Never push.**
- No "Co-Authored-By: Claude" or "Generated with Claude" lines.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged.
- If something needs `sudo`, a login or any manual step, stop and tell the team lead exactly what to do.
- The parent session is "NeuronMerging parent session". You may message it with design questions.

## Closing step

1. Write `docs/modules/M08b-1_report.md`: what you built, the job counts and estimated GPU-hours per group, the full output of every acceptance test, and open issues.
2. Commit it.
3. Send the parent session one line with the last commit hash and the test result.
4. Tell the team lead: "M08b-1 is done. Go back to the parent session and say done."
