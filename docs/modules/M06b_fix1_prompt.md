Before you paste this prompt, type these two commands in the new session:

```
/model opus
/effort xhigh
```

---

# M06b fix 1: NM-SiLU with an intercept

You are a **child session**. You make one change, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## The project in 5 lines

1. Study: remove the effect of wrong class labels from trained YOLO detectors (unlearning), and shrink them by merging similar channels (neuron merging).
2. Data: PASCAL VOC. Models: Ultralytics YOLOv8n and YOLO11n (SiLU activation). One RTX 4060 GPU (8 GB), running the block A queue while you work.
3. Design: `docs/STUDY_SPEC.md` Section 9.4 (NM-SiLU). Status: `docs/PROGRESS.md`.
4. Read `docs/modules/M06a_report.md` and `docs/modules/M06b_report.md` first, then `src/nmu/compress/nm.py`, `engine.py` and `__init__.py`.
5. Repository: `~/Code/Research/NeuronMerging`, branch `main`.

## Why this fix

M06b built NM-SiLU as specified: a removed channel `r` is replaced by `α` times its partner `q`, with `α = E[f g] / E[g²]`, `f = SiLU(S z + B)`, `g = SiLU(z)`, `z ~ N(β_q, γ_q²)`. This fit has no intercept. Partners are only weakly similar, so `B` is often large, and the fit pushes the constant part of `f` into `α`. On the smoke YOLOv8n (head only, `p = 0.3`), NM-SiLU gave mAP50-95 0.058 against 0.175 for NM-vanilla (M06b report, point 2). The parent saw the same on the trained block T models (class-confusion 10%, seed 0, head, `p = 0.3`, 32 test images): YOLOv8n 0.336 against 0.394, YOLO11n 0.257 against 0.295.

The team decided (10 December 2026): the main NM-SiLU becomes the **least-squares fit with an intercept**, `f ≈ α g + δ`. The old version stays as an ablation.

## Fixed decisions (do not change)

| Item | Rule |
|---|---|
| Coefficients | `α = Cov(f, g) / Var(g)`, `δ = E[f] − α E[g]`, with `z ~ N(β_q, |γ_q|²)`, 64-node Gauss–Hermite quadrature. If `Var(g) = 0`, use `α = S` and `δ = 0`. With several producers, `α` and `δ` are the means over producers, as for the current `α`. |
| Outgoing weights | Unchanged rule: add `α × outgoing weights of r` to the partner's consumer columns (every copy). |
| The constant `δ` | Removing `r` would lose the constant input `δ`. Put it back in every consumer: for consumer output channel `o`, the input `δ` through the removed columns adds `δ × Σ (kernel values of all copies of r in output o)`. If the consumer convolution is followed by a BatchNorm, subtract this from that BatchNorm's running mean. If it has no BatchNorm (the final head convolutions), add it to the convolution bias. Zero padding makes the shift inexact at image borders. Accept this and document it. |
| SPPF consumer | Max pooling keeps `α g + δ` exact only for `α ≥ 0`. For a removed channel whose consumer reads SPPF copies and whose `α < 0`, drop the channel (no compensation, no shift). |
| Names | `nm_silu`: the new version with the intercept. `nm_silu_noshift`: the M06b version (no intercept), kept as an ablation. `nm_vanilla`: unchanged. |
| Dropped channels | Unchanged: `cos < t` means drop, no compensation and no shift. |

## Your task

1. `nmu.compress.nm.silu_affine(S, B, mu, sigma) -> tuple[float, float]` (`α`, `δ`). Keep `silu_alpha` for `nm_silu_noshift`.
2. Extend the engine so a plan can carry the constant per removed member (for example a new optional `MergePlan` field `consumer_shift`), and apply it to every consumer as above. Keep every M06a and M06b test passing.
3. Register `nm_silu` (new) and `nm_silu_noshift` (old). Update `scripts/compress.py`.

**Out of scope:** Fold, designs, anything outside `src/nmu/compress/`, `scripts/compress.py` and test files.

## Tests

- `test_affine_identity`: `silu_affine(1, 0, μ, σ)` gives `α = 1`, `δ = 0` (to 1e-9) for 5 values of `μ` and `σ`.
- `test_affine_monte_carlo`: for 3 seeded random `(S, B, μ, σ)`, `α` and `δ` match a Monte Carlo estimate with 10⁶ samples to 1e-3.
- `test_affine_beats_noshift`: for the same cases, the Monte Carlo mean squared error of `α g + δ` is at most that of `α_noshift g`.
- `test_shift_interior_exact` (float64): a plan that removes one channel and carries only a shift `δ` (factor 0) changes the consumer's output at interior pixels by exactly the predicted constant (to 1e-10), for a consumer with BatchNorm and for a head convolution with a bias.
- `test_nm_silu_duplicates_exact`: an exact duplicate channel (`S = 1`, `B = 0`) still merges with output change below 1e-4 (`δ = 0`).
- `test_noshift_unchanged`: `nm_silu_noshift` gives exactly the state dict the M06b `nm_silu` gave (compare with `silu_alpha` and a zero shift).
- `test_nm_deterministic`: identical results for two calls of each method.
- Slow, GPU, informational (the numbers go in the report, no threshold): on the smoke YOLOv8n and YOLO11n, `test_map` on `smoke32` for `nm_silu`, `nm_silu_noshift` and `nm_vanilla` at `p = 0.3`, region `head` and region `all`, `repair="none"`.

## Acceptance tests (the parent re-runs exactly these)

```bash
pixi run test
pixi run pytest -q -m slow tests/test_nm.py tests/test_fold.py tests/test_designs.py tests/test_projection.py
pixi run pytest -q tests/test_compress_groups.py tests/test_compress_engine.py tests/test_compress_baselines.py
pixi run python scripts/compress.py --model <smoke yolov8n last.pt> --method nm_silu --p 0.3 --repair none --out <scratch folder>/fix1_check.pt
pixi run lint
git status --short          # must be empty
```

## Rules

- Talk to the team lead in very simple English: short sentences, few numbers.
- Never read or touch `private/`.
- **The run queue runs block A jobs from this working tree.** Edit only `src/nmu/compress/`, `scripts/compress.py` and test files. Never change `pixi.toml` or `pixi.lock`.
- Keep GPU tests small (batch 8 or less). Never stop, pause or add to the queue.
- Work on `main`. Commit locally. **Never push.**
- No "Co-Authored-By: Claude" or "Generated with Claude" lines.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged.
- You may message the session named "NeuronMerging parent session" with a design question if you are blocked.

## Closing step

1. Write `docs/modules/M06b_fix1_report.md`: what changed, the informational smoke numbers, the full output of every acceptance test, and open issues.
2. Commit it.
3. Do not message the parent session at the end. It is told automatically when your turn ends. End your final message with the last commit hash and whether every acceptance test passed. Do not end a turn while background tests still run.
