# Plan

Draft 2, 4 December 2026 (team answers recorded). The design is in `docs/STUDY_SPEC.md`. The current state is in `docs/PROGRESS.md`. After a restart, read `docs/PROGRESS.md` first.

## 1. Phases

| Phase | What happens | Done means |
|---|---|---|
| 1. Plan | Write the study spec and this plan. Ask the team the open questions. | Spec and plan written. The team has answered the questions in Section 8. |
| 2. Modules | Confirm the module list (Section 3), with goals, interfaces, tests, and model and effort per module. Create the public GitHub repository after a "yes". | Module list final in this file. Repository created and the first push done. |
| 3. Build | One child session per module, in dependency order. The parent checks each module and pushes it. | Every module passes its acceptance tests in the parent check and is pushed to `main`. |
| 4. Experiments | The run queue executes the experiment blocks (Section 5). The parent watches the queue and reports results. | All core blocks are logged. Results are summarised in `docs/PROGRESS.md`. |
| 5. Analysis and paper | Statistics, R figures, then the LaTeX paper for ATiGB 2027 (IEEEtran, A4, at most 6 pages with references). | Paper builds to PDF and passes the writing checks. Submitted through EasyChair by 30 March 2027. |

## 2. Phase 1 tasks

| # | Task | Done means | Status |
|---|---|---|---|
| 1.1 | Read the prompt, the literature review and the private material | Notes taken | done |
| 1.2 | Literature work: verify the merging papers, review the unlearning half, check Ultralytics versions, the VOC terms and 2027 venues | Section 6 and Appendix A of the spec | done |
| 1.3 | Write `docs/STUDY_SPEC.md` (20 sections plus self-review) | File complete | done |
| 1.4 | Write this plan | File complete | done |
| 1.5 | Summary for the team and the open questions | Answers received | done (4 Dec 2026) |

## 3. Modules (final list, Phase 2, 4 December 2026)

Each module is built by a child session. Each module has acceptance tests: exact commands that must pass. The parent re-runs them before pushing. The full child prompts go in `docs/modules/MXX_prompt.md` in Phase 3.

| ID | Module | Goal | Main outputs | Depends on | Acceptance tests (summary) | Model, effort |
|---|---|---|---|---|---|---|
| M01 | Repository and environment | pixi environment, package skeleton, config loader, licence files | `pixi.toml`, `pixi.lock`, `src/nmu/`, `configs/`, `tests/`, `README.md` stub, `LICENSE`, `CITATION.cff` | none | `pixi run test` passes. CUDA is visible. Ultralytics imports at the pinned version. The data root comes from `NM_DATA_ROOT` and is writable. | Sonnet, high (CUDA environments are fiddly) |
| M02 | PASCAL VOC data and views | Download, verify, convert to YOLO format, build the train, validation and test splits, and the dataset views (links plus own labels) | `src/nmu/data/voc.py`, `src/nmu/views.py`, `scripts/prepare_voc.py`, split lists, `results/data_counts.csv` | M01 | Counts logged and stable on re-run. Validation and training splits are disjoint. Difficult boxes are excluded but kept in a side file. A view loads with its own labels in Ultralytics. | Sonnet, high |
| M03 | Bad-label generator | Uniform and class-confusion flips, forget, retain and control lists, partner map builder, release files | `src/nmu/flips.py`, `scripts/make_flips.py`, `scripts/build_partner_map.py`, `release/flips/` with checksums (`release/partner_map.json` after E1) | M02 | Same seed gives identical checksums. Rates are exact. Both flip types share forget images. No box keeps its class. Retain and forget sets are disjoint and cover the training split. | Opus, xhigh |
| M04 | Training wrapper and logging | Train with the shared recipe, resume after a crash, log every run (GPU energy included), measure speed. Also train an in-memory model object (a custom trainer), because the stock Ultralytics trainer rebuilds the model from its YAML and would undo merging. That function returns FP32 weights, because Ultralytics saves FP16, which would erase small unlearning updates. | `src/nmu/train.py`, `scripts/train.py`, `scripts/throughput.py`, run log format | M01, M02 | Two-epoch smoke run on a tiny subset works. A killed run resumes. The log has config, seed, git commit, GPU, versions and times. | Sonnet, high |
| M05 | Evaluation and metrics | All metrics of spec Section 11 | `src/nmu/eval/`, `scripts/evaluate.py`, CSV and JSON outputs | M02, M03, M04 | Ground truth used as predictions gives mAP 1.0 and BLP 1.0 on bad labels. A model agrees fully with itself. The memorization AUC on two identical sets is near 0.5. Latency and FLOPs run. | Opus, xhigh |
| M06a | Compression machinery and baselines | Split-free C2f/C3k2, coupled channel groups (Torch-Pruning), a merge-plan engine, BN-scale pruning, weight quantization, BatchNorm recalibration, save and load, recovery fine-tune | `src/nmu/compress/` (engine part), `scripts/compress.py` | M01, M04, M05 | Conversion is exact. Duplicated channels merge with output change below 1e-4 for every group kind. Shapes kept. ONNX export works. A pruned model saves, reloads and trains. | Opus, xhigh |
| M06b | Merging methods | Fold (AR, calibration, naive), NM-SiLU, NM-vanilla, group-size designs G1 and G2, projection report for H3.3 | `src/nmu/compress/` (methods part), `scripts/projection_report.py` | M06a | Duplicates merge exactly. `p = 0` is the identity. Fold-AR is data-free and fixes variance. The SiLU coefficient matches Monte Carlo. Designs give the right cluster sizes. | Opus, max |
| M07 | Unlearning methods | FT, NegGrad+, SCRUB and SSD for YOLOv8 and YOLO11, timing, tuning grid | `src/nmu/unlearn/`, `scripts/unlearn.py` | M03, M04, M05 | On a tiny case, each method lowers the bad-class score on forget boxes. Losses stay finite. SSD changes only the dampened weights. Time is logged. | Opus, xhigh |
| M08 | Run queue and reboot recovery | Job registry from YAML, queue state file, restart after reboot, waiting for the data disk, block T definition | `src/nmu/queue/`, `configs/experiments/T.yaml`, `scripts/run_queue.sh`, `results/STATE.md`, systemd user unit | M04 | Dummy jobs: a killed queue resumes the unfinished job and skips finished ones. The queue waits for a missing data root. The state file stays correct. Block T has 68 jobs. | Sonnet, high |
| M08b-1 | Block A pipeline | Job generator for block A: 16 tuning jobs, 160 unlearning runs, the FT budget ablation, and the evaluation of every block T model. Registered in the M08 queue, idempotent jobs, no data path in any command. | `src/nmu/pipelines/`, `configs/experiments/A.yaml` | M05, M07, M08 | Block A builds the right number of jobs with the right dependencies. A dry run adds nothing. Each job type runs end to end on a smoke model. | Opus, high |
| M08b-2 | Pipelines for blocks B, C, D and L | Job generators and pipeline scripts: compression sweeps, the mild and strong ratio rule, the order pipelines, relapse sweeps, latency | `src/nmu/pipelines/`, `configs/experiments/{B,C,D,L}.yaml`, `scripts/pipeline_*.py` | M06b, M08b-1 | Each block builds the right number of jobs. Each pipeline runs end to end on a smoke model. The ratio rule picks the right ratios on hand-made numbers. | Opus, high |
| M09 | Analysis and statistics | Tidy result tables, paired statistics, intervals, TOST, Holm, trends, relapse and mechanism measures | `src/nmu/analysis/`, `results/*.csv` | M08b-2 | Synthetic data with known answers gives the right numbers. | Opus, high |
| M10 | R figures | All paper figures from the CSV files | `figures/*.R`, PDF figures | M09 | Each script runs and writes its figure. Okabe-Ito colours, Liberation Serif, legend below the x axis. | Sonnet, medium |
| M11a | Paper skeleton | LaTeX project for ATiGB 2027 (IEEEtran conference class, A4, at most 6 pages with references), result numbers and tables generated from `results/*.csv`, writing checks, build script. Text of Introduction, Related Work, Method and Experimental Setup. | `paper/`, `scripts/paper_numbers.py`, `scripts/paper_check.py`, `scripts/build_paper.sh` | M09, M10 | PDF builds and has at most 6 pages. No semicolons. Sentence-length report under the limits. All acronyms defined. References checked at the source. | Opus, high |
| M11b | Paper results | Results, Discussion, Conclusion and abstract from the final numbers, claims check | `paper/` | M11a, all core blocks | The writing checks pass with `--final`. Every claim traced to a CSV value. | Opus, xhigh |

### 3.1 Shared interfaces

Every child prompt repeats the parts it needs. A child may add functions, but never changes these without the parent.

**Repository layout**

| Path | Content | Module |
|---|---|---|
| `pixi.toml`, `pixi.lock`, `pyproject.toml` | Environment and the `nmu` package | M01 |
| `src/nmu/paths.py` | Paths from `NM_DATA_ROOT` | M01 |
| `src/nmu/data/voc.py` | VOC download, conversion, splits | M02 |
| `src/nmu/views.py` | Dataset views | M02 |
| `src/nmu/flips.py` | Bad labels, forget, retain and control sets | M03 |
| `src/nmu/train.py`, `src/nmu/runlog.py` | Training and run logs | M04 |
| `src/nmu/eval/` | Metrics | M05 |
| `src/nmu/compress/` | Merging, pruning, quantization | M06a, M06b |
| `src/nmu/unlearn/` | Unlearning methods | M07 |
| `src/nmu/queue/`, `scripts/run_queue.sh` | Run queue | M08 |
| `src/nmu/pipelines/` | Experiment blocks A to D and L | M08b-1, M08b-2 |
| `src/nmu/analysis/` | Statistics | M09 |
| `scripts/` | One thin command-line script per task | all |
| `configs/recipe.yaml`, `configs/experiments/*.yaml` | Training recipe, experiment blocks | M04, M08 |
| `tests/` | pytest. Fast tests by default, GPU tests marked `gpu`. | all |
| `release/` | Small public files: split lists, partner map, bad-label files, checksums | M02, M03 |
| `results/` | Small CSV summaries and `STATE.md` | M08, M09 |
| `figures/` | R scripts and figure PDFs | M10 |
| `paper/` | LaTeX | M11a, M11b |

**Data root layout** (`$NM_DATA_ROOT`, never in git)

| Path | Content |
|---|---|
| `datasets/voc/raw/` | Downloaded archives and the unpacked VOCdevkit |
| `datasets/voc/images/<image_id>.jpg` | One copy of every image |
| `datasets/voc/labels_clean/<image_id>.txt` | YOLO-format labels, difficult boxes removed |
| `datasets/voc/difficult/<image_id>.txt` | Difficult boxes, kept aside |
| `datasets/voc/views/<view_id>/images/` | Links to the images of one view |
| `datasets/voc/views/<view_id>/labels/` | The labels of that view |
| `datasets/voc/views/<view_id>.yaml` | Ultralytics dataset file for that view |
| `weights/` | Official pretrained weights (for example `yolov8n.pt`) |
| `runs/<block>/<run_id>/` | Training runs: Ultralytics output, `run_log.json`, `metrics.json` |
| `checkpoints/<block>/<model_id>.pt` | Unlearned and compressed models, each with its log |
| `logs/` | Queue logs |

**Names**

| Thing | Format | Example |
|---|---|---|
| Image | `voc07_<id>` or `voc12_<id>` | `voc07_000005`, `voc12_2008_000002` |
| Class index | Ultralytics VOC order, 0 = aeroplane … 19 = tvmonitor | |
| Flip set | `<type>_r<rate in %, 2 digits>_s<seed>` | `confusion_r10_s0`, `uniform_r05_s2` |
| View | `clean`, `<flip set>` (original-model training data), `retain_r<rate>_s<seed>`, `val`, `test`, `forget_bad_<flip set>`, `forget_true_<flip set>`, `control_<type>_s<seed>` | `retain_r10_s0` |
| Training run | `T-<model>-<view>-e<epochs>`. Clean runs share the view `clean`, so their view part is `clean_s<seed>`. | `T-yolov8n-confusion_r10_s0-e100`, `T-yolov8n-clean_s1-e100` |
| Other runs | `<block>-<model>-<flip set>-<method>-<setting>` | `A-yolo11n-confusion_r10_s3-scrub-c2` |

**Fixed function signatures**

| Module | Signature |
|---|---|
| `nmu.paths` | `data_root() -> Path`, `repo_root() -> Path`, `voc_dir() -> Path`, `views_dir() -> Path`, `runs_dir() -> Path`, `ckpt_dir() -> Path`, `weights_dir() -> Path`, `release_dir() -> Path`, `setup_ultralytics() -> None` (project-local Ultralytics settings), `pretrained(name: str) -> Path` (official weights, stored under the data root) |
| `nmu.data.voc` | `CLASS_NAMES: list[str]`, `prepare(force: bool = False) -> None`, `split_ids(name: str) -> list[str]` (name is `train`, `val` or `test`), `image_path(image_id: str) -> Path`, `read_labels(image_id: str) -> np.ndarray` (rows: class, x, y, w, h, normalised) |
| `nmu.flips` | `FlipSet` (flip_type, rate, seed, forget_ids, bad_labels table), `make_flipset(flip_type, rate, seed, partner_map=None) -> FlipSet`, `make_control(flip_type, seed, partner_map=None) -> FlipSet`, `build_partner_map(confusion: np.ndarray) -> dict[int, int]`, `write_release(fs, out_dir) -> None`, `load_flipset(flip_id: str) -> FlipSet` |
| `nmu.views` | `make_view(view_id: str, image_ids: list[str], labels: dict[str, np.ndarray] | None = None, val_view: str = "val") -> Path` (returns the dataset YAML), `link_mode() -> str` |
| `nmu.train` | `train(run_id: str, model: str, data: Path, seed: int, epochs: int, **overrides) -> Path` (run folder, resumable), `train_module(run_id: str, model: nn.Module, data: Path, seed: int, epochs: int, **overrides) -> nn.Module` `train_module` returns the trainer's in-memory EMA model in FP32 and also saves `weights/last_fp32.pt`. |
| `nmu.runlog` | `RunLog(run_dir: Path, config: dict)`, a context manager that writes `run_log.json` (config, seed, git commit and dirty flag, GPU name, driver, package versions, start, end, wall-clock seconds, GPU energy in kWh) |
| `nmu.eval` | `evaluate(model, flip_id: str | None, ref_model=None, parts=("test", "forget", "control", "agreement")) -> dict[str, float]`, `efficiency(model) -> dict`, `latency(model, device: str) -> dict` |
| `nmu.compress` | `compress(model, method: str, p: float, repair: str, calib_ids: list[str] | None = None, region: str = "all", group_design: dict | None = None, seed: int = 0) -> tuple[nn.Module, dict]` (the dict is a per-group report), `register(name, plan_fn)`, `save_model(model, path: Path, report: dict | None = None) -> None`, `load_model(path: Path) -> nn.Module`. Every compressed model stays FP32. |
| `nmu.unlearn` | `unlearn(model, method: str, flip_id: str, hparams: dict, seed: int) -> tuple[nn.Module, dict]` (the dict holds wall-clock time and energy) |

**Model choice rule.** If a cheaper child fails the same module twice, the next attempt moves up one level (Haiku to Sonnet, Sonnet to Opus).

**Build order.** M01, M02, M03, M04, M08, then the first experiments (E0 to E3) start on the GPU. While block T trains, M05, M07 and M08b-1 are built, so block A can follow block T on the GPU without a gap. Then M06a, M06b and M08b-2 while block A runs. Then M09, M10 and M11a while the queue runs, and M11b after it. (M08b was split into M08b-1 and M08b-2 on 10 December 2026, team decision. M11 was split into M11a and M11b on 11 December 2026 by the parent, because the results text needs the finished queue.) Children that test on the GPU during training must use tiny models and small batches.

## 4. How each module is checked (Phase 3)

1. Write the child prompt to `docs/modules/MXX_prompt.md`. Copy it to the clipboard with `wl-copy`.
2. The team opens a new session, sets the model and effort, pastes the prompt, and comes back with "done".
3. The parent reads the diff, re-runs every acceptance test, and checks that nothing from `private/`, no dataset, no weights and no run output is staged or committed.
4. If it passes: push to `main`, update `docs/PROGRESS.md`, go to the next module. If it fails: write a short fix prompt and repeat. A failing module is never pushed.

## 5. Experiments

### 5.1 Run order

| Step | Experiment | Needs | GPU-hours (estimate) | Done means |
|---|---|---|---|---|
| E0 | Smoke test and throughput test (both models) | M04 | 2 | Done 4 Dec 2026: 80 to 94 s per steady epoch, image cache off. |
| E1 | Clean YOLOv8n, seed 0, once with 100 epochs (`T-yolov8n-clean_s0-e100`, reused by block T) and once with 50 epochs (`T-yolov8n-clean_s0-e50`) | E0 | 2.8 (measured) | Done 4 Dec 2026. Epoch rule: keep 100. Partner map built at confidence 0.25. |
| E2 | Generate all bad labels (CPU only) | E1, M03 | 0 | Done 4 Dec 2026 (all 20 study sets, 10 controls). |
| E3 | Block T: all 68 trainings, headline setting first. Added to the queue only after the class-confusion views exist. | E2, M08 | about 119 (measured speed) | All original, retraining and clean models trained and logged. |
| E4 | Block A: unlearning tuning (seed 0, 10%), then all 160 unlearning runs | E3 (partly), M08b-1 | 56 (+10 evaluation) | All unlearned models evaluated. |
| E5 | Block B: compression sweeps and ablations, then the mild and strong ratio choice on validation | E3, M08b-2 | 25 | Ratio choice logged. Compression results logged. |
| E6 | Block C: order pipelines | E4, E5, M08b-2 | 51 | All pipelines logged. |
| E7 | Block D: relapse sweeps and the mechanism measures | E6 | 23 | Relapse results logged. |
| E8 | Block L: efficiency and latency | E5 | 2 | Table of parameters, FLOPs, size and latency. |
| E9 | Optional blocks O1 to O8, by priority: O1, O3, O2, O8, O4, O6, O7, O5 | team decision | up to about 410 | As each block |

**Core total:** first estimate 470 GPU-hours. After measuring the real speed in E1: **about 270 GPU-hours (about 11 days)**. See spec Section 14.

**Priority inside block T.** 1. Original and retraining models at class-confusion 10% for seed 0 (both models). 2. Seeds 1 to 4 of that setting. 3. Uniform 10%. 4. Rates 5% and 20%. 5. The remaining clean models. This way the headline results come first, and E4 can start on seed 0 while the rest of block T trains.

### 5.2 Rules during experiments

- Before each block: check free space on both disks. Warn the team if a disk falls below 15% free.
- Before each block longer than a few minutes: tell the team what it is for and how long it takes, and wait for a "yes".
- If a run is going and the team needs the GPU: pause the queue, do not kill the run.
- After each block: a short plain-English summary in `docs/PROGRESS.md`, and a note if the plan must change.
- Every number in any document comes from a logged run.

## 6. Analysis and paper

| Step | Work | Done means |
|---|---|---|
| P1 | M09 statistics on all logged results | Result tables in `results/`. Hypotheses marked as supported or not. |
| P2 | M10 figures in R | All figures built from CSV files |
| P3 | Results summary for the team | Plain-English summary in `docs/PROGRESS.md` |
| P4 | M11a and M11b paper, in the chosen venue's template | PDF builds. Writing checks pass. Every page checked by eye. |
| P5 | Internal mock review and fixes | Review notes answered |
| P6 | Submission | Submitted before the deadline |

## 7. Run queue and reboots

**Choice: a systemd user service, not tmux.** A tmux session dies with a reboot, so someone would have to restart the queue by hand. A systemd user service starts again by itself when the user logs in, and it can restart the queue after a crash. It needs no `sudo`, because it runs as the user. The data disk is mounted by the desktop at login, so the service and the disk appear at about the same time. The queue script therefore waits until the data root exists before it starts any job (option (a) in the prompt). We do not recommend adding the disk to `/etc/fstab` (option (b)): it needs `sudo`, and an NTFS entry that fails at boot can stop the system from starting normally. The cost of option (a): after a reboot, nothing runs until someone logs in. Turning on automatic login in the desktop settings removes this cost (a manual step, optional).

The queue saves a checkpoint every epoch, resumes the unfinished run, skips finished runs and keeps `results/STATE.md` current (done, running, waiting, failed).

## 8. Manual steps for the team

| When | Step | Who |
|---|---|---|
| Now | Answer the Phase 1 questions | Team lead |
| Phase 2 | Say "yes" to creating the public GitHub repository and to the first push | Team lead |
| Phase 3, each module | Open a new Claude Code session in the project folder, type the model and effort commands, paste the prompt, come back and say "done" | Team lead |
| Before each long GPU block | Say "yes" to the block, after reading what it is for and how long it takes | Team lead |
| During training | Keep the PC on and logged in (the data disk mounts only after login). Optional: turn on automatic login. | Team lead |
| Optional | One-hour manual search of IEEE Xplore and Google Scholar for YOLO merging and detector unlearning | Team |
| Before the paper module | Give the author list, and ask ATiGB about the "specific author" that makes the paper free | Team |
| Submission | EasyChair account, upload by 30 March 2027, registration by 30 May 2027 | Team |

## 9. Rules for everyone (parent and children)

- Heavy files (VOC, runs, checkpoints, caches, large logs) live only under the data root, read from the `NM_DATA_ROOT` environment variable. Never hard-code a path. Never use a USB drive.
- The `private/` folder is never read by children, never committed, and never quoted in public files.
- Work on `main` only. No pull requests. Children commit locally and never push. The parent pushes only after re-running and passing the module's tests.
- No "Co-Authored-By: Claude" or "Generated with Claude" lines anywhere.
- Before every commit: `git status`, and check that no file from `private/`, no dataset, no weights and no run output is staged.
- pixi lives at `~/.pixi/bin/pixi` and is not on PATH: `export PATH=$HOME/.pixi/bin:$PATH`.
