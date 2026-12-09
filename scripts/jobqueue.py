"""Run queue: add jobs, run them one by one, pause, resume, show the state.

Usage:
  pixi run python scripts/jobqueue.py add configs/experiments/T.yaml [--dry-run]
  pixi run python scripts/jobqueue.py add-cmd --id ID --block B --est-hours H [--priority P] \
      [--deps A,B] -- <command ...>
  pixi run python scripts/jobqueue.py run [--exit-when-idle]
  pixi run python scripts/jobqueue.py status
  pixi run python scripts/jobqueue.py pause [--now]
  pixi run python scripts/jobqueue.py resume
  pixi run python scripts/jobqueue.py retry ID

The queue lives in $NM_DATA_ROOT/queue/queue.sqlite. STATE.md is rewritten at every change
(results/STATE.md, or the file in NMU_STATE_FILE). NMU_POLL_SECONDS (default 60) is how often
an idle runner looks for new jobs.
`add --dry-run` prints the jobs per group and the estimated GPU-hours, and adds nothing.
Exit codes: 0 ok, 1 error, 2 data disk missing, 3 another runner already holds the lock.
"""

import argparse
import os
import sys
from pathlib import Path

from nmu.queue import lock, proc, runner, state
from nmu.queue.store import Job


def dry_run_report(store, jobs: list[Job]) -> str:
    """Jobs and estimated GPU-hours per group, and how many are already in the queue."""
    from nmu.queue.blocks import group_of

    groups: dict[str, list[Job]] = {}
    for job in jobs:
        groups.setdefault(group_of(job.block, job.id), []).append(job)
    blocks = ", ".join(sorted({j.block for j in jobs})) or "-"
    total = sum(j.est_hours for j in jobs)
    lines = [f"Block {blocks}: {len(jobs)} jobs, {total:.2f} GPU-hours (estimated)"]
    width = max((len(g) for g in groups), default=0)
    for name, members in groups.items():
        hours = sum(j.est_hours for j in members)
        lines.append(f"  {name:<{width}}  {len(members):>4} jobs  {hours:8.2f} GPU-hours")
    present = {row["id"] for row in store.list()}
    already = sum(j.id in present for j in jobs)
    lines.append(
        f"Would add {len(jobs) - already} jobs ({already} already in the queue). "
        "Nothing was added (dry run)."
    )
    return "\n".join(lines)


def cmd_add(store, args) -> int:
    from nmu.queue.blocks import load_block

    jobs = load_block(Path(args.block_yaml))
    if args.dry_run:
        print(dry_run_report(store, jobs))
        return 0
    added = store.add(jobs)
    print(f"Added {added} of {len(jobs)} jobs ({len(jobs) - added} already in the queue).")
    return 0


def cmd_add_cmd(store, args) -> int:
    deps = [d for d in args.deps.split(",") if d]
    job = Job(
        id=args.id, block=args.block, cmd=args.command, deps=deps,
        est_hours=args.est_hours, priority=args.priority,
    )  # fmt: skip
    added = store.add([job])
    print(f"Added job {args.id}." if added else f"Job {args.id} is already in the queue.")
    return 0


def cmd_run(store, args) -> int:
    try:
        fd = runner.acquire_lock(store)
    except lock.RunnerLocked as err:
        print(err, file=sys.stderr)
        return runner.EXIT_LOCKED
    poll = float(os.environ.get("NMU_POLL_SECONDS", "60"))
    run = runner.Runner(store, store.path.parent.parent, runner.default_state_path(), poll_s=poll)
    try:
        return run.run(exit_when_idle=args.exit_when_idle)
    finally:
        os.close(fd)


def status_line(store) -> str:
    summary = store.summary()
    text = (
        f"waiting {summary['waiting']}, running {summary['running']}, "
        f"done {summary['done']}, failed {summary['failed']}, "
        f"remaining {summary['remaining_hours']} GPU-hours"
    )
    reason = state.pause_reason(store.path.parent)
    if reason:
        text += f"\nPAUSED: {reason}"
        if any(proc.is_frozen(r["pid"]) for r in store.list("running")):
            text += "\nThe running job is frozen (SIGSTOP). `resume` continues it."
    return text


def cmd_status(store, args) -> int:
    return 0


def cmd_pause(store, args) -> int:
    runner.pause(store, now=args.now)
    print("Queue paused. The running job is frozen." if args.now else "Queue paused.")
    return 0


def cmd_resume(store, args) -> int:
    runner.resume(store)
    print("Queue resumed.")
    return 0


def cmd_retry(store, args) -> int:
    runner.retry(store, args.id)
    print(f"Job {args.id} is waiting again.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command_name", required=True)
    p = sub.add_parser("add", help="add the jobs of a block file")
    p.add_argument("block_yaml")
    p.add_argument("--dry-run", action="store_true",
                   help="print the jobs per group and the GPU-hours, add nothing")  # fmt: skip
    p.set_defaults(func=cmd_add)
    p = sub.add_parser("add-cmd", help="add one custom job; the command follows after --")
    p.add_argument("--id", required=True)
    p.add_argument("--block", required=True)
    p.add_argument("--est-hours", type=float, required=True)
    p.add_argument("--priority", type=int, default=5)
    p.add_argument("--deps", default="")
    p.set_defaults(func=cmd_add_cmd)
    p = sub.add_parser("run", help="run jobs one by one")
    p.add_argument("--exit-when-idle", action="store_true", help="stop when nothing can run")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("status", help="rewrite STATE.md and print the summary")
    p.set_defaults(func=cmd_status)
    p = sub.add_parser("pause", help="start no new job (--now: also freeze the running one)")
    p.add_argument("--now", action="store_true")
    p.set_defaults(func=cmd_pause)
    p = sub.add_parser("resume", help="remove the pause and unfreeze")
    p.set_defaults(func=cmd_resume)
    p = sub.add_parser("retry", help="set a failed job back to waiting")
    p.add_argument("id")
    p.set_defaults(func=cmd_retry)
    return parser


def main(argv: list[str]) -> int:
    command = []
    if "--" in argv:  # everything after -- is the job command
        split = argv.index("--")
        argv, command = argv[:split], argv[split + 1 :]
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command_name == "add-cmd":
        if not command:
            parser.error("add-cmd needs the command after --")
        args.command = command
    try:
        store = runner.default_store()
    except RuntimeError as err:  # data disk not mounted
        print(f"error: {err}", file=sys.stderr)
        return 2
    try:
        code = args.func(store, args)
        if args.command_name != "run" and not getattr(args, "dry_run", False):
            state.write_state(store, runner.default_state_path())
        if args.command_name == "status":
            print(status_line(store))
        return code
    except (ValueError, KeyError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
