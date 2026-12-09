# M05 report: evaluation and metrics

The child session built and committed the code (commits `4d0a05a` to `e185635`) but ended before its closing step, so it wrote no report. The parent wrote this report from its own check on 10 December 2026.

## What was built

| File | Content |
|---|---|
| `src/nmu/eval/core.py` | Pure metric functions: `box_iou`, `match_boxes`, `preference_share`, `wrong_share`, `auc_from_losses`, `agreement_f1`. A share over zero rows is NaN. |
| `src/nmu/eval/run.py` | Model runners: letterbox and ground-truth mapping, `raw_predictions`, `per_image_losses` (one batched assignment, each image normalised as if alone), `ultra_val` with per-image validator statistics, `bootstrap_map`. Every runner works on a frozen FP32 copy in deterministic mode. |
| `src/nmu/eval/__init__.py` | `evaluate`, `efficiency`, `latency`, the reference-prediction cache (keyed by SHA-256), `boxes.npz` and `test_stats.npz` output |
| `scripts/evaluate.py` | Command line: evaluates one model and writes `metrics.json`. `--limit N` is for quick checks only. |
| `tests/test_eval_core.py`, `tests/test_eval_run.py`, `tests/test_evaluate.py` | All tests the prompt asked for, plus extra edge cases |
| `tests/test_block_T.py` | Reads `est_hours` from `T.yaml` (changed to 1.9 after E1) |

Extra keys beyond spec Section 11: `forget_boxes`, `test_boxes`, `mem_forget_loss`, `mem_control_loss`, `params_fused`, `gflops_fused`, `onnx_bytes`, `lat_gpu_util_pct`, `lat_gpu_other_pct`, `lat_cpu_load1`. Part `val` gives the validation mAP alone, for tuning without the test split.

## Parent check (10 December 2026)

| Check | Result |
|---|---|
| `pixi run test` | 169 passed, 72 deselected |
| `pixi run pytest -q -m slow tests/test_eval_core.py tests/test_eval_run.py tests/test_evaluate.py` | 21 passed, 24 deselected (95.7 s) |
| `scripts/evaluate.py` on the M04 smoke YOLOv8n, flip set `uniform_r05_s0`, itself as reference, parts test, forget, control, agreement, efficiency | Runs. `agree_f1` = 1.0. Table below. |
| `pixi run lint` | All checks passed |
| `git status --short` | Empty before the parent's own files |
| Diff read in full | Matches spec Section 11 and the interfaces in `docs/PLAN.md` 3.1. No data path, no private file, no heavy file. |

Printed table of the script run (smoke model, so the numbers only show that each metric works):

| Key | Value |
|---|---|
| `test_map` | 0.4341 |
| `test_map50` | 0.5749 |
| `val_map` | 0.4433 |
| `forget_blp` | 0.1005 |
| `forget_missed` | 0.0011 |
| `forget_map50_bad` | 0.0051 |
| `forget_map50_true` | 0.5675 |
| `test_tcr_pair` | 0.1167 |
| `test_wrong_rate` | 0.3082 |
| `agree_f1` | 1.0000 |
| `mem_auc` | 0.5074 |
| `params` | 3,142,620 |
| `gflops` | 8.7745 |
| `onnx_mb` | 12.7649 |
| `eval_seconds` | 239.5 |

## Open issues

- One full evaluation took about 4 minutes, not the 2 minutes planned. The training queue shared the GPU, and the run included the ONNX export. Block A has about 250 evaluations, so evaluation needs about 16 GPU-hours, not 10.
- Latency was not measured in the parent check, because block T uses the GPU. Latency belongs to block L, which runs when no training job runs.
