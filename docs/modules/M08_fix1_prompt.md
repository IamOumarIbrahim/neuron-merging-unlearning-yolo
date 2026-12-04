Before you paste this prompt, type these two commands in the new session (skip them if you paste this into the open M08 session):

```
/model sonnet
/effort medium
```

---

# M08 fix 1: rename the queue command, keep STATE.md out of git

You are a **child session**. You fix one module, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## Context in 5 lines

1. Repository: `~/Code/Research/NeuronMerging` (YOLO unlearning and neuron merging study). Run `export PATH=$HOME/.pixi/bin:$PATH` first.
2. Module M08 built the run queue. Read `docs/modules/M08_report.md`.
3. **The bug.** The queue command is `scripts/queue.py`. When Python runs any script in `scripts/`, it puts that folder first on the import path. Then `import queue` inside PyTorch loads `scripts/queue.py` instead of the standard library. So `pixi run python scripts/train.py --help` fails with `ImportError: cannot import name 'Queue' from 'queue'`, and every training job of the queue would fail. The `sys.path` fix inside `scripts/queue.py` protects only that one file.
4. The mistake was in the parent's prompt, not in your work.
5. **Second point.** `results/STATE.md` changes at every job, so `git status` is never clean during a run.

## Your task

1. Rename `scripts/queue.py` to `scripts/jobqueue.py` with `git mv`. Remove the `sys.path` workaround at its top (no longer needed). Update every reference: `scripts/run_queue.sh`, the tests, `configs/experiments/T.yaml` comments, the README, docstrings and `docs/modules/M08_report.md` (add a short "Fix 1" section at the end, do not rewrite the rest).
2. Add `results/STATE.md` to `.gitignore`, and remove it from git if it is tracked (`git rm --cached`). Nothing else changes in the queue.
3. Add `tests/test_scripts_start.py`:
   - `test_no_script_shadows_stdlib`: no file name in `scripts/*.py` (without `.py`) is in `sys.stdlib_module_names`.
   - `test_scripts_help`: for every `scripts/*.py`, `subprocess.run([sys.executable, script, "--help"])` from the repository root exits with code 0 within 60 seconds. This would have caught the bug.

**Out of scope:** any other change to the queue logic.

## Acceptance tests (the parent re-runs exactly these)

```bash
pixi run test
pixi run pytest -q tests/test_scripts_start.py tests/test_queue_store.py tests/test_queue_runner.py tests/test_queue_boot.py tests/test_block_T.py
pixi run python scripts/train.py --help            # must print the usage, no ImportError
pixi run python scripts/jobqueue.py status         # must work (prints the summary)
pixi run lint
git grep -n "scripts/queue.py" -- ':!docs/modules/M08_prompt.md' ':!docs/modules/M08_fix1_prompt.md' ; echo "exit=$?"   # must print exit=1
git status --short                                 # must be empty
```

You are done only when every test passes. Run them all and paste the full output into the report section.

## Rules

- Talk to the team lead in very simple English: short sentences.
- Never read or touch `private/`. Never write the data-root path into a tracked file.
- Do not start the real queue. Do not enable the service. Do not touch the running GPU job (a training run is in progress).
- Work on `main`. Commit locally. **Never push.** No "Co-Authored-By: Claude" or "Generated with Claude" lines.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged.

## Closing step

Commit, then tell the team lead: "M08 fix 1 is done. Go back to the parent session and say done."
