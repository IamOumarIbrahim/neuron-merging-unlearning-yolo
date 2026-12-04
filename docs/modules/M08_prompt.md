Before you paste this prompt, type these two commands in the new session:

```
/model sonnet
/effort high
```

---

# M08: run queue that survives reboots

You are a **child session**. You build one module, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## The project in 5 lines

1. Study: remove the effect of wrong class labels from trained YOLO detectors (unlearning), and shrink them by merging similar channels (neuron merging).
2. Data: PASCAL VOC. Models: Ultralytics YOLOv8n and YOLO11n. One RTX 4060 GPU (8 GB), which also drives the desktop.
3. The core experiments need about 470 GPU-hours, so one queue runs for about three weeks, day and night.
4. Design: `docs/STUDY_SPEC.md` (Sections 10 and 14). Plan: `docs/PLAN.md` (read Sections 3.1, 5, 7 and 9 before you start). Status: `docs/PROGRESS.md`.
5. Repository: `~/Code/Research/NeuronMerging`, public on GitHub as `neuron-merging-unlearning-yolo`, branch `main`.

## What already exists

- M01: pinned pixi environment, package `nmu`, `nmu.paths` (`data_root()`, `repo_root()`, `runs_dir()`). Run `export PATH=$HOME/.pixi/bin:$PATH`.
- M02, M03: VOC views and bad-label views, for example `$NM_DATA_ROOT/datasets/voc/views/confusion_r10_s0.yaml`.
- M04: `scripts/train.py --run-id ID --model NAME --data YAML --seed S --epochs E --block T`. It skips finished runs (`DONE` file), resumes unfinished ones from `last.pt`, refuses a different epoch count for an existing run, and writes `run_log.json` with wall time and GPU energy. Read `docs/modules/M04_report.md`.
- The data root is on a second hard disk that the desktop mounts **only after the user logs in**. The repository is on the main disk.

## Your task

Build a generic job queue that runs one GPU job at a time, keeps its state on disk, restarts by itself after a crash or a reboot, waits for the data disk, and shows its state in `results/STATE.md`. Then define the first experiment block (block T, the 68 trainings) in YAML.

**Out of scope:** starting the real queue (the parent does that after the team says "yes"), enabling the systemd service (the parent asks the team first), any training code.

## Goal, architecture, stack

**Goal:** the parent can type `pixi run python scripts/queue.py add configs/experiments/T.yaml` and then leave the queue running for weeks. Any reboot or crash costs at most the current epoch.

**Architecture:** a job is a shell command plus metadata. The queue does not know what a job does. The jobs themselves are idempotent (training skips or resumes). State lives in an SQLite file on the data disk. `scripts/run_queue.sh` waits for the data disk, then starts the runner. A systemd **user** service (no `sudo`) starts that script at login and restarts it after a crash. The choice and its reason are in `docs/PLAN.md` Section 7.

**Stack:** Python standard library (`sqlite3`, `subprocess`, `signal`, `shutil.disk_usage`), PyYAML, bash, systemd user units.

## Interfaces

`src/nmu/queue/`:

- `@dataclass class Job`: `id: str`, `block: str`, `cmd: list[str]`, `deps: list[str]`, `est_hours: float`, `priority: int` (lower runs first).
- `nmu.queue.store.QueueStore(path: Path)` on `$NM_DATA_ROOT/queue/queue.sqlite`, with the table `jobs(id, block, cmd, deps, est_hours, priority, status, attempts, pid, started, finished, log_path, added)`. Statuses: `waiting`, `running`, `done`, `failed`. Methods: `add(jobs: list[Job]) -> int` (skips IDs that already exist, returns the number added), `next_runnable() -> Job | None` (waiting, all deps done, lowest priority then oldest), `mark(id, status, **fields)`, `recover() -> list[str]` (jobs marked `running` whose process no longer exists go back to `waiting`, and their IDs are returned), `summary() -> dict`.
- `nmu.queue.blocks.block_T(cfg: dict) -> list[Job]`: builds the training jobs of block T from `configs/experiments/T.yaml`.
- `nmu.queue.state.write_state(store, path: Path) -> None`: renders `results/STATE.md`.

`scripts/queue.py` subcommands:

| Command | Effect |
|---|---|
| `add <block.yaml>` | Add that block's jobs |
| `add-cmd --id ID --block B --est-hours H [--priority P] [--deps A,B] -- <command ...>` | Add one custom job |
| `run` | Recover, then run jobs one by one until none is runnable. Then wait, checking every 60 seconds for new jobs. |
| `status` | Rewrite `results/STATE.md` and print the summary |
| `pause` | Finish the current job, then start no new one (a `PAUSE` file next to the database) |
| `pause --now` | Also freeze the current job's process group (SIGSTOP). This is a pause, not a kill. |
| `resume` | Remove `PAUSE` and unfreeze (SIGCONT) |
| `retry ID` | Set a failed job back to `waiting` |

Runner rules:

- One job at a time. Each job runs in its own process group. Its output goes to `$NM_DATA_ROOT/logs/jobs/<job id>.log`.
- Exit code 0 means `done`. Any other code means `failed`, and the job retries once by itself. After two failures it stays `failed`, and jobs that depend on it wait. All other jobs go on.
- Before each job, check free space on the data disk and on the main disk. Below 15% free: a warning in the log and in `STATE.md`. Below 5% free: pause the queue.
- `STATE.md` is rewritten at every status change. It shows: counts per status, the running job with its start time and estimated end (from `est_hours`), the next 10 waiting jobs, failed jobs with their log file names (relative to the data root), the free space of both disks, the remaining estimated GPU-hours, and the time of the last update. No absolute paths and no host name.

`scripts/run_queue.sh`:

- Reads `NM_DATA_ROOT` from the environment, or from the repository's `.env`.
- Waits until that folder exists. Check every `NMU_WAIT_SECONDS` seconds (default 30). Log once when waiting starts and once when the disk appears.
- Then: `export PATH=$HOME/.pixi/bin:$PATH`, change to the repository, and `exec pixi run python scripts/queue.py run`.
- Logs to `$NM_DATA_ROOT/logs/queue.log` (or to stderr while the disk is missing).

systemd (prepare only, do not enable):

- `scripts/systemd/nmu-queue.service.in`: a user unit with `ExecStart=@REPO@/scripts/run_queue.sh`, `Restart=on-failure`, `RestartSec=60`, `WantedBy=default.target`.
- `scripts/install_queue_service.sh`: renders the unit into `~/.config/systemd/user/nmu-queue.service` with the real repository path, runs `systemctl --user daemon-reload`, and **prints** (does not run) the command to enable it: `systemctl --user enable --now nmu-queue.service`.

`configs/experiments/T.yaml` and `block_T`:

| Item | Value |
|---|---|
| Models | `yolov8n`, `yolo11n` |
| Epochs | 100 (one field, so the parent can switch to 50) |
| Clean runs | view `clean`, seeds 0, 1, 2 |
| Retraining runs | views `retain_r05_s{0,1,2}`, `retain_r10_s{0,1,2,3,4}`, `retain_r20_s{0,1,2}` |
| Original-model runs | views `uniform_r{05,10,20}_s{0,1,2}`, `confusion_r{05,10,20}_s{0,1,2}`, `confusion_r10_s3`, `confusion_r10_s4` |
| Run ID | `T-<model>-<view>-e<epochs>`. Clean runs share one view, so their view part is `clean_s<seed>` (for example `T-yolov8n-clean_s1-e100`) while the YAML is `clean.yaml`. |
| Command | `pixi run python scripts/train.py --run-id <id> --model <model> --data {views_dir}/<view>.yaml --seed <seed> --epochs <epochs> --block T`. The runner replaces the placeholder `{views_dir}` with `nmu.paths.views_dir()` just before it starts the job, so neither the database nor any tracked file holds the data-root path. |
| `est_hours` | 3.5 each |
| Priority | 1: `confusion_r10_s0` and `retain_r10_s0`, both models. 2: seeds 1 to 4 of class-confusion 10% and their retraining views. 3: uniform 10%. 4: rates 5% and 20%. 5: clean runs. |
| Total | 68 jobs |

The view YAML path is built at run time from `nmu.paths.views_dir()` (through the `{views_dir}` placeholder), never written into a tracked file or the queue database.

## Review focus (failure modes no one asked about, but a user will hit)

1. The PC reboots while a job runs. On the next start, that job shows `running` with a dead process ID. `recover()` must put it back to `waiting`, and the job must run again (training then resumes by itself).
2. The data disk is not mounted yet at start. The runner must wait, not create the data folder on the main disk and not crash in a loop.
3. Two runners start at once (the service plus a manual start). Only one may run jobs. Use a lock file on the data disk with the process ID, and refuse to start if a live runner holds it.
4. `pause --now` leaves a frozen process. `resume` must unfreeze it, and `status` must show it as paused.
5. A job's command fails at once (for example a missing view file). It must fail twice, then stay `failed` with a readable log, and the queue must go on with other jobs.

## Tasks

### Task 1: store and jobs

**Files:** create `src/nmu/queue/__init__.py`, `src/nmu/queue/store.py`, `tests/test_queue_store.py`.

- [ ] Step 1: tests (all in a temporary folder):
  - `test_add_idempotent`: adding the same 3 jobs twice gives 3 rows.
  - `test_next_respects_deps_and_priority`: with jobs A (priority 2), B (priority 1, depends on A) and C (priority 3), the order is A, B, C.
  - `test_recover_dead_running`: a job marked `running` with a process ID that does not exist goes back to `waiting`.
  - `test_failed_blocks_dependents`: when A fails for good, B (which depends on A) is never returned, and C still is.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

### Task 2: runner, pause and state file

**Files:** create `src/nmu/queue/runner.py`, `src/nmu/queue/state.py`, `scripts/queue.py`, `tests/test_queue_runner.py`.

- [ ] Step 1: tests (temporary data root through `NM_DATA_ROOT`, dummy jobs made of short `python -c` commands that sleep and write a file):
  - `test_runs_in_order`: three dummy jobs finish in order, and their marker files exist.
  - `test_crash_recovery`: start `queue.py run` in a subprocess, kill it (SIGKILL) while a 10-second dummy job runs, start it again, and the job completes. No job runs twice at the same time.
  - `test_retry_then_fail`: a job that exits with code 1 runs exactly twice, ends `failed`, and the next job still runs.
  - `test_pause_resume`: `pause` stops new jobs after the current one, and `resume` continues. `pause --now` freezes a running dummy job (its process state is `T`), and `resume` unfreezes it.
  - `test_single_runner`: a second `queue.py run` exits at once with a clear message while the first holds the lock.
  - `test_state_md`: `STATE.md` lists the counts, the running job and the failed jobs, and contains neither the temporary data-root path nor the host name.
  - `test_disk_warning`: with `shutil.disk_usage` monkeypatched to 10% free, `STATE.md` shows the warning. At 4% free, the queue pauses.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

### Task 3: wait for the disk, systemd files, block T

**Files:** create `scripts/run_queue.sh`, `scripts/systemd/nmu-queue.service.in`, `scripts/install_queue_service.sh`, `configs/experiments/T.yaml`, `src/nmu/queue/blocks.py`, `tests/test_queue_boot.py`, `tests/test_block_T.py`.

- [ ] Step 1: tests:
  - `test_waits_for_disk`: run `scripts/run_queue.sh` with `NM_DATA_ROOT` set to a folder that does not exist yet and `NMU_WAIT_SECONDS=1`. Create the folder after 3 seconds. The runner then starts (its lock file appears), and the folder was not created by the script.
  - `test_service_template`: the rendered unit (rendered into a temporary folder in the test) has the repository path in `ExecStart`, plus `Restart=on-failure` and `WantedBy=default.target`.
  - `test_block_T`: `block_T` returns exactly 68 jobs with unique IDs (the three clean runs per model differ by `clean_s<seed>`). The first priority holds 4 jobs: both models for `confusion_r10_s0` and `retain_r10_s0`. Every command calls `scripts/train.py` with the right view, seed and epochs. No command contains an absolute data-root path (they are built at run time).
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

## Acceptance tests (the parent re-runs exactly these)

From the repository root, after `export PATH=$HOME/.pixi/bin:$PATH`:

```bash
pixi run test
pixi run pytest -q tests/test_queue_store.py tests/test_queue_runner.py tests/test_queue_boot.py tests/test_block_T.py
bash -n scripts/run_queue.sh && bash -n scripts/install_queue_service.sh && echo "syntax ok"
pixi run lint
git status --short          # must be empty
```

You are done only when every test passes. Run them all and paste the full output into your report.

## Rules

- Talk to the team lead in very simple English: short sentences, few numbers.
- Never read or touch `private/`.
- The queue database, logs and caches go under the data root. Never write the data-root path into a tracked file.
- Do not start the real queue and do not enable the service. Tests use temporary folders only.
- Work on `main`. Commit locally. **Never push.**
- No "Co-Authored-By: Claude" or "Generated with Claude" lines.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged.
- If something needs `sudo`, a login or any manual step, stop and tell the team lead exactly what to do.

## Closing step

1. Write `docs/modules/M08_report.md`: what you built, how to start, pause and resume the queue, how to install the service, the full output of every acceptance test, and open issues.
2. Commit it.
3. Tell the team lead: "M08 is done. Go back to the parent session and say done."
