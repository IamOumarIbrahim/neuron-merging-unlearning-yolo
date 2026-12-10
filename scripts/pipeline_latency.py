"""Parameters, FLOPs, ONNX size and latency of one architecture (block L).

Usage:
  pixi run python scripts/pipeline_latency.py --source T-yolov8n-confusion_r10_s0-e100 \
      --flip-id confusion_r10_s0 --method fold --repair ar --p strong [--design G1:5] \
      [--region neck] [--retries 10] [--wait 60]
  pixi run python scripts/pipeline_latency.py --source T-... --flip-id ... --method none
  pixi run python scripts/pipeline_latency.py --source T-... --flip-id ... --method int8

--method none measures the unmerged source. int8 and int4 are simulated, so they get
parameters, FLOPs and size only. Latency: GPU (PyTorch FP16) and CPU (ONNX Runtime). If
another process uses the GPU, wait --wait seconds and measure again, at most --retries
times, then fail. Output: ckpt_dir()/L/<architecture id>/metrics.json, DONE last.

Exit codes: 0 done or already done, 1 bad input, a missing model or a busy GPU.
"""

import argparse
import sys

from nmu.pipelines import ids, steps


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--source", required=True, help="source model ID")
    p.add_argument("--flip-id", required=True, help="flip set (seed of the compression)")
    p.add_argument("--method", required=True, help="none, a plan method, int8 or int4")
    p.add_argument("--repair", default="none")
    p.add_argument("--p", default=None, help="ratio, mild or strong")
    p.add_argument("--design", default=None, help="G1:g or G2:g")
    p.add_argument("--region", default="all")
    p.add_argument("--retries", type=int, default=10)
    p.add_argument("--wait", type=float, default=60.0, help="seconds between GPU retries")
    steps.add_hook_args(p)
    return p


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)

    def body() -> int:
        out = steps.latency(
            args.source, args.method, flip_id=args.flip_id, repair=args.repair, p=args.p,
            design=ids.parse_design(args.design), region=args.region, retries=args.retries,
            wait_s=args.wait, hooks=steps.hooks_from(args),
        )  # fmt: skip
        print(f"{out['arch']}: done")
        return 0

    return steps.run_main(body)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
