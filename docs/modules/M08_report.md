# M08 report: run queue that survives reboots

## What was built

A generic job queue. A job is a shell command plus metadata. The queue does not know what a job does. The jobs are idempotent (training skips or resumes), so a restart is safe.

| Part | File |
|---|---|
| Job and SQLite store | `src/nmu/queue/store.py` |
| Process helpers (alive, frozen, stop a process group) | `src/nmu/queue/proc.py` |
| Runner lock (one runner only) | `src/nmu/queue/lock.py` |
| Runner, pause, resume, retry | `src/nmu/queue/runner.py` |
| `results/STATE.md` | `src/nmu/queue/state.py` |
| Block T job builder | `src/nmu/queue/blocks.py`, `configs/experiments/T.yaml` |
| Command line | `scripts/jobqueue.py` |
| Wait for the data disk, then start | `scripts/run_queue.sh` |
| systemd user unit (prepared, not enabled) | `scripts/systemd/nmu-queue.service.in`, `scripts/install_queue_service.sh` |

State is in `$NM_DATA_ROOT/queue/queue.sqlite`. Logs of jobs are in `$NM_DATA_ROOT/logs/jobs/<job id>.log`. The queue log is `$NM_DATA_ROOT/logs/queue.log`. No data-root path is written into a tracked file or into the database (job logs are stored as paths relative to the data root, and `{views_dir}` is expanded only when a job starts).

## How the five review-focus failure modes are handled

1. **Reboot during a job.** At start the runner takes the lock, then `recover(reap=True)`. A `running` job whose process is gone goes back to `waiting`. The attempt is not counted as a failure. A job process that is still alive but has no runner (runner was killed) is an orphan: it is stopped (SIGTERM, then SIGKILL) and the job is queued again, so two copies never run at once. The process ID is checked together with the process start time, so a reused process ID after a reboot is never signalled by mistake. Training then resumes from `last.pt` by itself.
2. **Data disk not mounted.** `run_queue.sh` waits (every `NMU_WAIT_SECONDS`, default 30). It never creates the data folder. It logs once to stderr when waiting starts and once to `queue.log` when the folder appears.
3. **Two runners.** `flock` on `queue/runner.lock`, with the process ID inside. A second `jobqueue.py run` exits at once with code 3 and the message "A queue runner is already running (process ID N)". The system drops the lock when the owner dies, so no stale lock is possible.
4. **`pause --now`.** Sends SIGSTOP to the job's process group. `resume` sends SIGCONT. `status` and `STATE.md` show `PAUSED` and `FROZEN`.
5. **Job fails at once.** It runs twice, then stays `failed`. The log has one header line per attempt plus the error text (also for a missing program). Other jobs go on. Jobs that depend on it wait.

## How to use

```bash
export PATH=$HOME/.pixi/bin:$PATH
pixi run python scripts/jobqueue.py add configs/experiments/T.yaml      # adds 68 jobs (238 GPU-hours)
pixi run python scripts/jobqueue.py add-cmd --id X --block B --est-hours 1 [--priority 5] [--deps A,B] -- <command ...>
pixi run python scripts/jobqueue.py run                                 # runner (the service does this)
pixi run python scripts/jobqueue.py status                              # rewrite STATE.md, print summary
pixi run python scripts/jobqueue.py pause                               # finish the current job, start no new one
pixi run python scripts/jobqueue.py pause --now                         # also freeze the current job (SIGSTOP)
pixi run python scripts/jobqueue.py resume                              # remove PAUSE, unfreeze (SIGCONT)
pixi run python scripts/jobqueue.py retry ID                            # failed job back to waiting
```

Extra: `run --exit-when-idle` stops when nothing can run (used by the tests). `NMU_POLL_SECONDS` (default 60) is how often an idle runner looks for new jobs. `NMU_STATE_FILE` moves `STATE.md` (used by the tests, so they never touch `results/`).

**Install the service (needs no sudo; do this only after the team says yes):**

```bash
bash scripts/install_queue_service.sh          # writes the unit, runs daemon-reload, PRINTS the enable command
systemctl --user enable --now nmu-queue.service
systemctl --user status nmu-queue.service
journalctl --user -u nmu-queue.service -f
```

To stop for good: `systemctl --user disable --now nmu-queue.service`. To free the GPU for a while: `jobqueue.py pause --now`, later `jobqueue.py resume`.

## Block T

68 jobs: 6 clean + 22 retraining + 40 original. Priority 1: 4 jobs, 2: 16, 3: 6, 4: 36, 5: 6. 3.5 h each, so 238 GPU-hours (matches `docs/PLAN.md` E3). The block file has one `epochs` field. The training seed is the `s<N>` of the view name. `T-yolov8n-clean_s0-e100` is also made by E1: it is skipped by its `DONE` file, so it costs no time.

## Decisions to know about

- Extra column `pid_start` in the `jobs` table (start time of the job process). It makes the process check safe after a reboot.
- A failed first attempt retries at once (same priority position), not at the end of the queue.
- When the runner gets SIGTERM/SIGINT (service stop), it stops the job and puts it back to `waiting` without counting a failure.
- (Replaced by Fix 1 below: the script had the name of a standard-library module. It is now `scripts/jobqueue.py`.)
- Exit code 3 means "another runner holds the lock".

## Acceptance test output (run from the repository root)

```text
$ pixi run test
✨ Pixi task (test): pytest -q -m "not slow"
........................................................................ [ 52%]
.................................................................        [100%]
137 passed, 51 deselected in 45.61s

$ pixi run pytest -q tests/test_queue_store.py tests/test_queue_runner.py tests/test_queue_boot.py tests/test_block_T.py
.................................                                        [100%]
33 passed in 29.00s

$ bash -n scripts/run_queue.sh && bash -n scripts/install_queue_service.sh && echo "syntax ok"
syntax ok

$ pixi run lint
✨ Pixi task (lint): ruff check src tests scripts
All checks passed!

$ git status --short
(empty)
```

## Not tested here (needs a real desktop session or the team)

- The real systemd service, a real reboot, and the real login-time mount. Tests use temporary folders, a stand-in `pixi` and no `systemctl`. The unit file was only rendered, never loaded by systemd.
- A real GPU job. No training was started.

## Open issues

1. **`results/STATE.md` is rewritten at every change, so it will make `git status` dirty during the run.** The parent decides: commit it now and then, or add it to `.gitignore`.
2. **If a manual runner is running and the service starts too**, the service runner exits with code 3 and systemd restarts it every 60 s (harmless noise in the journal). Stop the manual runner before enabling the service.
3. **No `cancel` command.** If the epoch count in `T.yaml` is changed after `add`, the old `-e100` jobs stay in the queue (run IDs differ). Decide 100 or 50 before `add`.
4. **Low disk (below 5%) pauses the queue but does not resume by itself.** Free space, then run `resume`.
5. **After a reboot nothing runs until someone logs in** (the data disk mounts at login). Optional: automatic login in the desktop settings.
6. **The data-disk check is "the folder exists".** If the desktop ever leaves an empty mount-point folder before the disk is mounted, the runner would start too early and fail at the first job (it would then retry and, after two failures, mark jobs `failed`; use `retry`). This is not the case with the current mount.

## Fix 1: rename the queue command, keep STATE.md out of git

**The bug.** The command was the file `queue.py` in `scripts/`. Python puts the `scripts/` folder first on the import path, so `import queue` inside PyTorch loaded that file instead of the standard library. Every other script failed, for example `scripts/train.py --help` gave `ImportError: cannot import name 'Queue' from 'queue'`. The `sys.path` fix inside the file protected only that one script. The mistake was in the parent's prompt.

**The fix.**
- `queue.py` in `scripts/` is now `scripts/jobqueue.py` (`git mv`). The `sys.path` workaround is removed. All references are updated (`run_queue.sh`, tests, `T.yaml`, docstring). The text above was updated to the new name. The queue logic did not change.
- `results/STATE.md` is in `.gitignore` (it was not tracked, so there was nothing to remove from git). `git status` stays clean during a run.
- New `tests/test_scripts_start.py`: no script name clashes with the standard library, and every `scripts/*.py --help` exits with code 0. Before the rename, 4 of the 5 scripts failed this test (`build_partner_map.py`, `make_flips.py`, `throughput.py`, `train.py`), and the name test failed.

**Acceptance test output (Fix 1):**

```text
$ pixi run test
✨ Pixi task (test): pytest -q -m "not slow"
........................................................................ [ 50%]
........................................................................ [100%]
144 passed, 51 deselected in 47.82s

$ pixi run pytest -q tests/test_scripts_start.py tests/test_queue_store.py tests/test_queue_runner.py tests/test_queue_boot.py tests/test_block_T.py
........................................                                 [100%]
40 passed in 31.58s

$ pixi run python scripts/train.py --help
usage: train.py [-h] [--smoke] [--run-id RUN_ID] [--model MODEL] [--data DATA]
                [--seed SEED] [--epochs EPOCHS] [--block BLOCK]

Train one run with the shared recipe, or run the smoke test.

Usage:
  pixi run python scripts/train.py --run-id T-yolov8n-clean_s0-e100 --model yolov8n       --data <view yaml> --seed 0 --epochs 100 [--block T] [--key value ...]
  pixi run python scripts/train.py --smoke
...

$ pixi run python scripts/jobqueue.py status
waiting 0, running 0, done 0, failed 0, remaining 0.0 GPU-hours

$ pixi run lint
✨ Pixi task (lint): ruff check src tests scripts
All checks passed!

$ git grep -n "scripts/queue.py" -- ':!docs/modules/M08_prompt.md' ':!docs/modules/M08_fix1_prompt.md' ; echo "exit=$?"
exit=1
$ git status --short
(empty after the commit)
```
