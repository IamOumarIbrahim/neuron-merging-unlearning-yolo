Before you paste this prompt, type these two commands in the new session:

```
/model opus
/effort xhigh
```

---

# M03: bad-label generator, forget and retain sets

You are a **child session**. You build one module, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## The project in 5 lines

1. Study: remove the effect of wrong class labels from trained YOLO detectors (unlearning), and shrink them by merging similar channels (neuron merging).
2. Data: PASCAL VOC. Models: Ultralytics YOLOv8n and YOLO11n. One RTX 4060 GPU (8 GB).
3. Three questions: how close cheap unlearning gets to retraining; whether to unlearn or merge first; whether merging brings the wrong labels back.
4. Design: `docs/STUDY_SPEC.md` (read Sections 0 and 7.2 carefully). Plan and shared interfaces: `docs/PLAN.md` (Sections 3.1 and 9). Status: `docs/PROGRESS.md`.
5. Repository: `~/Code/Research/NeuronMerging`, public on GitHub as `neuron-merging-unlearning-yolo`, branch `main`.

## What already exists

- M01: pinned pixi environment and package `nmu`. Run `export PATH=$HOME/.pixi/bin:$PATH`. Paths: `nmu.paths` (`data_root()`, `voc_dir()`, `views_dir()`, `release_dir()`).
- M02: VOC on the data disk. `nmu.data.voc`: `CLASS_NAMES`, `split_ids(name)` for `train` (14,896 images, 36,033 boxes), `val` (1,655), `test` (4,952), `image_path(image_id)`, `read_labels(image_id) -> np.ndarray` (float32, n × 5: class, x, y, w, h). `nmu.views.make_view(view_id, image_ids, labels=None, val_view="val") -> Path` builds an Ultralytics dataset of symbolic links plus its own label files, and `link_mode()`. Base views `clean`, `val` and `test` exist. Read `docs/modules/M02_report.md`.
- Before any Ultralytics call, run `nmu.paths.setup_ultralytics()`, so runs and weights go to the data root, never into the repository. Pretrained weights: `nmu.paths.pretrained("yolov8n.pt")`.

## Your task

Build the code that injects wrong class labels ("bad labels"), defines the forget set, the retain set and the control set, builds the matching dataset views, writes the public release files, and builds the class-pair map for class-confusion flips. This code decides what every later experiment means. A silent mistake here ruins the whole study, so test it hard.

**Out of scope:** training, metrics, unlearning, merging. Do not run long GPU jobs (the slow test below trains for one epoch on 32 images only).

## Goal, architecture, stack

**Goal:** deterministic, tested bad-label sets for every flip type, rate and seed in the study, released as small files with checksums, plus the views that training and evaluation will use.

**Architecture:** `nmu.flips` holds pure functions: given the split lists and labels, a flip type, a rate, a seed and (for class-confusion) a partner map, it returns a `FlipSet`. `write_release` and `load_flipset` move a `FlipSet` to and from `release/flips/`. `scripts/make_flips.py` builds the release files and the views. `scripts/build_partner_map.py` builds the partner map from a trained model's confusion matrix.

**Stack:** numpy (Generator, PCG64), pandas, networkx (`max_weight_matching`), PyYAML, Ultralytics (only in the partner-map script).

## Fixed decisions (from spec Section 7.2, do not change)

| Item | Rule |
|---|---|
| Unit | The image. Every box of a chosen image gets a bad label. Box coordinates never change. |
| Eligible images | Training-split images with at least one box in their clean labels. |
| Forget-set size | `n_f = floor(rate × 14,896 + 0.5)`: 745 at 5%, 1,490 at 10%, 2,979 at 20% (149 at the optional 1%). Error if larger than the number of eligible images. |
| Selection | `rng = numpy.random.default_rng([seed, 0])`, `perm = rng.permutation(sorted eligible IDs)`, forget set = the first `n_f` of `perm`, stored sorted. So for one seed the sets are nested: 5% ⊂ 10% ⊂ 20%. Selection never depends on the flip type. |
| Uniform flip | `rng_u = numpy.random.default_rng([seed, 1])`. Go through the forget IDs in sorted order and their boxes in file order. For each box draw `k = rng_u.integers(0, 19)`, and set bad class = `k` if `k < true` else `k + 1`. |
| Class-confusion flip | bad class = `partner_map[true class]`. `partner_map` is required, else `ValueError`. |
| Partner map | From a 20 × 20 confusion matrix (if 21 × 21, drop the last row and column, which is background): `S = C + C.T`, zero diagonal, complete graph on 20 classes with edge weight `S[i, j]` (edges added in sorted `(i, j)` order), `networkx.max_weight_matching(G, maxcardinality=True)`. Result: 10 disjoint pairs, used as swaps in both directions. |
| Control set | All eligible validation images, every box flipped by the same rule. Uniform uses `default_rng([seed, 2])`. Its ID is `control_<type>_s<seed>`. |
| Retain set | Training split minus the forget set. It depends only on rate and seed. |
| Flip-set ID | `<type>_r<rate in %, 2 digits>_s<seed>`, type `uniform` or `confusion`. Examples: `uniform_r05_s0`, `confusion_r10_s3`. |
| Study sets | Both types × rates 5, 10, 20% × seeds 0, 1, 2, plus `confusion_r10_s3` and `confusion_r10_s4`. Retain sets for every (rate, seed) used. Controls for both types and seeds 0 to 4. |

## Interfaces (fixed in `docs/PLAN.md` 3.1)

`src/nmu/flips.py`:

- `@dataclass(frozen=True) class FlipSet`: `flip_type: str`, `rate: float` (1.0 for a control set), `seed: int`, `forget_ids: tuple[str, ...]` (sorted; for a control set, its image IDs), `bad_labels: pandas.DataFrame` with columns `image_id, box_index, cls_true, cls_bad, x, y, w, h`, sorted by `image_id, box_index`. Property `flip_id -> str`.
- `make_flipset(flip_type: str, rate: float, seed: int, partner_map: dict[int, int] | None = None) -> FlipSet`
- `make_control(flip_type: str, seed: int, partner_map: dict[int, int] | None = None) -> FlipSet`
- `retain_ids(rate: float, seed: int) -> list[str]`
- `build_partner_map(confusion: np.ndarray) -> dict[int, int]`
- `load_partner_map(path: Path | None = None) -> dict[int, int]` (default `release/partner_map.json`)
- `write_release(fs: FlipSet, out_dir: Path | None = None) -> Path` (default `release/flips/<flip_id>/`)
- `load_flipset(flip_id: str) -> FlipSet`
- `flip_labels(fs: FlipSet) -> dict[str, np.ndarray]`: for every image in the flip set, its full label array with the bad classes in place.

## Release files (small text, tracked in git, CC BY 4.0)

| File | Content |
|---|---|
| `release/flips/<flip_id>/forget_ids.txt` | One image ID per line, sorted |
| `release/flips/<flip_id>/bad_labels.csv` | Columns of the table above, floats with 6 decimals |
| `release/flips/control_<type>_s<seed>/bad_labels.csv` and `image_ids.txt` | Same, for the control sets |
| `release/flips/retain_r<rate>_s<seed>.txt` | Retain IDs, sorted |
| `release/partner_map.json` | `{"pairs": [[a, b], ...], "map": {"0": b0, ...}, "source_run": "...", "confusion_csv": "release/partner_confusion.csv"}` |
| `release/partner_confusion.csv` | The 20 × 20 confusion counts used |
| `release/flips/SHA256SUMS` | `sha256sum` format, every file under `release/flips/` |
| `release/LICENSE.md` | "The files in `release/` are licensed under CC BY 4.0 (link). They refer to PASCAL VOC images, which stay under the Flickr terms of use." |
| `release/README.md` | What each file is, and how to rebuild it with `scripts/make_flips.py` |

## Views built by `scripts/make_flips.py` (on the data disk, through `nmu.views.make_view`)

| View ID | Images | Labels | `val_view` |
|---|---|---|---|
| `<flip_id>` | Training split | Clean, except forget images get their bad labels | `val` |
| `retain_r<rate>_s<seed>` | Retain set | Clean | `val` |
| `forget_bad_<flip_id>` | Forget set | Bad labels | itself |
| `forget_true_<flip_id>` | Forget set | Clean (true) labels | itself |
| `control_<type>_s<seed>` | Control set | Flipped labels | itself |

CLI: `scripts/make_flips.py --all` makes every study set. It makes the uniform sets, the retain sets and the uniform controls even if `release/partner_map.json` does not exist yet. In that case it prints one clear line saying the class-confusion sets wait for the partner map. `--flip-id <id>` makes one set. Both are idempotent: a second run changes no file.

`scripts/build_partner_map.py --weights <path to last.pt> --source-run <run id>`: runs Ultralytics validation of that model on the `val` view, takes `metrics.confusion_matrix.matrix`, writes `release/partner_confusion.csv` and `release/partner_map.json`, and prints the 10 pairs with class names.

## Review focus (failure modes no one asked about, but a user will hit)

1. A forget image keeps one box with its true class (for example, a uniform draw that lands on the true class). Every box in a forget image must change class.
2. Different flip types or rates for one seed pick different images. They must share images (types) and be nested (rates), or the shared retraining model is wrong.
3. Validation or test images end up in a forget or retain set. Forget and retain sets come from the training split only. Control sets come from validation only.
4. A view is built for a flip set, then the flip set changes, and the old `labels.cache` is reused. `make_view` clears it. Test that the labels Ultralytics loads match the flip set.
5. Running `--all` twice, or on another day, gives different files. Everything must be byte-identical (checksums).

## Tasks

### Task 1: partner map

**Files:** create `src/nmu/flips.py` (partner-map part), `tests/test_partner_map.py`.

- [ ] Step 1: tests:
  - `test_known_optimum`: a synthetic 20 × 20 matrix with large counts on exactly 10 known pairs and small noise elsewhere gives exactly those pairs.
  - `test_involution`: for any non-negative matrix (try 5 seeded random ones, including all zeros), the map has 20 keys, no class maps to itself, and `m[m[c]] == c` for all `c`.
  - `test_background_dropped`: a 21 × 21 input gives the same map as its top-left 20 × 20 block.
  - `test_deterministic`: 10 calls on the same matrix give the same map.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement `build_partner_map` and `load_partner_map`.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

### Task 2: flip sets

**Files:** extend `src/nmu/flips.py`. Create `tests/test_flips.py`. Use a fixed synthetic partner map in the tests (for example pairs (0,1), (2,3), …, (18,19)). Never the real one.

- [ ] Step 1: tests:
  - `test_sizes`: `n_f` is 745, 1,490 and 2,979 for 5, 10 and 20%.
  - `test_nested_rates`: for seed 0, the 5% set ⊂ the 10% set ⊂ the 20% set.
  - `test_types_share_images`: for each rate and seed, the uniform and class-confusion sets have identical `forget_ids`.
  - `test_seeds_differ`: seeds 0 and 1 give different sets at 10%.
  - `test_every_box_changes`: in every flip set and control set, `cls_bad != cls_true` for every row, and every box of every forget image has a row.
  - `test_confusion_map`: for class-confusion, `cls_bad == map[cls_true]` on every row.
  - `test_uniform_spread`: in `uniform_r20_s0`, for each true class with at least 100 boxes, the bad classes cover all 19 other classes and pass a chi-square test of uniformity at p > 0.001.
  - `test_boxes_unchanged`: `x, y, w, h` equal the clean labels to 1e-6.
  - `test_partition`: retain ∪ forget = training split, they are disjoint, and no ID in any forget, retain or control set is in the test split. Control IDs are all in the validation split.
  - `test_reproducible`: making the same set twice gives equal DataFrames (`pandas.testing.assert_frame_equal`).
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement `make_flipset`, `make_control`, `retain_ids` and `flip_labels`.
- [ ] Step 4: run them and see them pass.
- [ ] Step 5: commit.

### Task 3: release files and views

**Files:** extend `src/nmu/flips.py`. Create `scripts/make_flips.py`, `scripts/build_partner_map.py`, `release/LICENSE.md`, `release/README.md`, `tests/test_release_views.py`.

- [ ] Step 1: tests:
  - `test_release_roundtrip`: `load_flipset(write_release(fs))` equals `fs` for one uniform and one class-confusion set (written to a temporary folder).
  - `test_release_bytes_stable`: writing the same set twice gives identical SHA-256 values.
  - `test_view_labels` (marked `slow`): build the views for `uniform_r05_s0` into the real views folder. In view `uniform_r05_s0`, the label file of every forget image equals `flip_labels(fs)`, and 50 random non-forget images have clean labels. View `retain_r05_s0` has exactly the retain IDs. Loading view `forget_bad_uniform_r05_s0` with the Ultralytics dataset class gives the bad classes.
  - `test_partner_script` (marked `slow`, `gpu`): train a YOLOv8n for 1 epoch on a 32-image view at `imgsz=320`, run `scripts/build_partner_map.py` on its `last.pt` with the output redirected to a temporary folder, and check that the JSON has 10 pairs covering all 20 classes. (The real partner map is built later by the parent from the real clean model.)
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement `write_release`, `load_flipset`, both scripts and the two release documents.
- [ ] Step 4: run `pixi run python scripts/make_flips.py --all` (it makes the uniform sets, retain sets and uniform controls now), then run it again and confirm that `sha256sum -c release/flips/SHA256SUMS` passes and `git status` shows no change after the second run. Then run all tests.
- [ ] Step 5: commit (code, tests, release files).

## Acceptance tests (the parent re-runs exactly these)

From the repository root, after `export PATH=$HOME/.pixi/bin:$PATH`:

```bash
pixi run test
pixi run pytest -q -m slow tests/test_partner_map.py tests/test_flips.py tests/test_release_views.py
pixi run python scripts/make_flips.py --all      # second run: no file changes
sha256sum -c release/flips/SHA256SUMS | grep -v ': OK$' ; echo "exit=$?"   # must print exit=1
pixi run lint
git status --short                                # must be empty
```

You are done only when every test passes. Run them all and paste the full output into your report.

## Rules

- Talk to the team lead in very simple English: short sentences, few numbers.
- Never read or touch `private/`.
- Views and caches go under the data root only. `release/` holds only small text files. Never write the data-root path into a tracked file.
- Work on `main`. Commit locally. **Never push.**
- No "Co-Authored-By: Claude" or "Generated with Claude" lines.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged.
- If something needs `sudo`, a login or any manual step, stop and tell the team lead exactly what to do.

## Closing step

1. Write `docs/modules/M03_report.md`: what you built, the sizes of every set, the number of bad boxes per set, the full output of every acceptance test, and open issues.
2. Commit it.
3. Tell the team lead: "M03 is done. Go back to the parent session and say done."
