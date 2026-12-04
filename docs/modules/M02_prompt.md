Before you paste this prompt, type these two commands in the new session:

```
/model sonnet
/effort high
```

---

# M02: PASCAL VOC data and dataset views

You are a **child session**. You build one module, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## The project in 5 lines

1. Study: remove the effect of wrong class labels from trained YOLO detectors (unlearning), and shrink them by merging similar channels (neuron merging).
2. Data: PASCAL VOC. Models: Ultralytics YOLOv8n and YOLO11n. One RTX 4060 GPU (8 GB).
3. Three questions: how close cheap unlearning gets to retraining; whether to unlearn or merge first; whether merging brings the wrong labels back.
4. Design: `docs/STUDY_SPEC.md` (read Section 7.1). Plan and shared interfaces: `docs/PLAN.md` (read Sections 3.1 and 9). Status: `docs/PROGRESS.md`.
5. Repository: `~/Code/Research/NeuronMerging`, public on GitHub as `neuron-merging-unlearning-yolo`, branch `main`.

## What already exists (module M01)

- A pinned pixi environment (Python 3.12, torch 2.14.1 with CUDA 13.0, Ultralytics 8.4.226, Torch-Pruning 1.6.1). Run `export PATH=$HOME/.pixi/bin:$PATH`, then `pixi run test`. Read `docs/modules/M01_report.md`.
- Package `nmu` in `src/nmu/`. Use `nmu.paths`: `data_root()`, `voc_dir()` (= data root / `datasets/voc`), `views_dir()` (= `voc_dir()/views`), `release_dir()` (= repository / `release`), `setup_ultralytics()`.
- The data root is on a second, spinning hard disk (NTFS, mounted by the desktop, about 340 GB free). Its path is only in the untracked `.env`. Never write that path into a tracked file.

## Your task

Download PASCAL VOC 2007 and 2012, convert it to YOLO format, build the train, validation and test splits, and build the "view" mechanism that later modules use to train on modified labels.

**Out of scope:** label flips (M03), training (M04), any metric code (M05).

## Goal, architecture, stack

**Goal:** one clean copy of VOC on the data disk, fixed split lists in the repository, and a function that makes an Ultralytics dataset from any list of image IDs with any labels, without copying images.

**Architecture:** `nmu.data.voc` downloads, checks and converts. Every image is stored once, under a global ID. `nmu.views.make_view` builds a folder of links to images plus its own label files, and an Ultralytics dataset YAML for it. The YAML files live on the data disk, so they may contain absolute paths.

**Stack:** Python standard library (`xml.etree`, `tarfile`, `hashlib`, `urllib` or `requests`), numpy, pandas, PyYAML, Ultralytics (only to check that a view loads).

## Fixed decisions (from the spec, do not change)

| Item | Value |
|---|---|
| Archives | `VOCtrainval_06-Nov-2007.tar` (460,032,000 bytes), `VOCtest_06-Nov-2007.tar` (451,020,800 bytes), `VOCtrainval_11-May-2012.tar` (1,999,639,040 bytes) |
| Primary source | `https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/` and `.../voc2012/` (the official pages, they redirect to a mirror) |
| Fallback source | Ultralytics mirror: `https://github.com/ultralytics/assets/releases/download/v0.0.0/` with the same names but `.zip`. Use it only if the official download fails, and log which one was used. |
| Image lists | `ImageSets/Main/trainval.txt` for VOC2007 and VOC2012, `ImageSets/Main/test.txt` for VOC2007 |
| Expected counts | VOC2007 trainval 5,011, VOC2012 trainval 11,540, VOC2007 test 4,952, pool 16,551 |
| Global image ID | `voc07_<id>` for VOC2007, `voc12_<id>` for VOC2012 (for example `voc07_000005`, `voc12_2008_000002`) |
| Classes | 20 VOC classes, in the order of the Ultralytics `VOC.yaml` (0 = aeroplane … 19 = tvmonitor). Store as `CLASS_NAMES`. |
| Difficult objects | Removed from the labels, exactly as the Ultralytics `VOC.yaml` conversion does. A missing `difficult` tag counts as 0. Difficult boxes go to a side file. |
| Box conversion | Exactly the Ultralytics `VOC.yaml` conversion (it subtracts 1 for VOC's 1-based pixels). Read it in the installed package: `ultralytics/cfg/datasets/VOC.yaml`. |
| Validation split | 10% of the pool, chosen with `numpy.random.default_rng(0)` from the pool sorted by ID: shuffle, take the first `round(0.1 × 16,551)` = 1,655 as validation. The other 14,896 are the training split. |
| Test split | VOC2007 test, all 4,952 images |

If a downloaded count differs from the expected count, do not change the expectation. Stop and report it.

## Data layout (under the data root)

| Path | Content |
|---|---|
| `datasets/voc/raw/` | The three archives and the unpacked `VOCdevkit/` |
| `datasets/voc/images/<image_id>.jpg` | One copy of every image (move or copy from `VOCdevkit`, then the unpacked folders may stay) |
| `datasets/voc/labels_clean/<image_id>.txt` | YOLO labels `class x y w h`, normalised, difficult removed. An image with no box gets an empty file. |
| `datasets/voc/difficult/<image_id>.txt` | The difficult boxes, same format |
| `datasets/voc/views/<view_id>/images/<image_id>.jpg` | Links to the images |
| `datasets/voc/views/<view_id>/labels/<image_id>.txt` | This view's labels |
| `datasets/voc/views/<view_id>.yaml` | Ultralytics dataset file |

## Review focus (failure modes no one asked about, but a user will hit)

1. The download stops halfway (network, reboot). A second run must resume or restart cleanly and never accept a truncated archive (check the byte size, then store a SHA-256).
2. The data disk is NTFS. Symbolic links may fail there. `make_view` must try a symbolic link first, then a hard link, and fail with a clear message if both fail. It must never silently copy gigabytes.
3. Ultralytics finds a label by replacing the last `/images/` in the image path with `/labels/`. If it resolved the link to the real image, it would read `datasets/voc/labels/...`, which does not exist, or worse, the wrong labels. A test must prove that a view's own labels are the ones Ultralytics loads.
4. The same image appearing in both training data and test data would leak test data. Check it by content hash, not only by name.
5. Running `prepare` twice must not change any output file (same checksums).

## Tasks

### Task 1: download and verify

**Files:** create `src/nmu/data/__init__.py`, `src/nmu/data/voc.py`, `tests/test_voc_download.py`, `scripts/prepare_voc.py`, `release/voc_sources.csv` (written by the code).

**Interfaces:**
- Consumes: `nmu.paths.voc_dir()`.
- Produces: `nmu.data.voc.download() -> dict[str, Path]` (archive name to path). It writes `release/voc_sources.csv` with the columns `archive, url_used, bytes, sha256`.

- [ ] Step 1: tests. `test_sizes_checked` (a fake truncated file in a temporary folder is rejected and re-downloaded, using a monkeypatched downloader), `test_sources_csv` (after a real `download()`, marked `slow`: three rows, byte sizes equal the table above, the SHA-256 values are 64 hex characters).
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement `download()` with resume or restart, a size check against the table, SHA-256, and the fallback source.
- [ ] Step 4: run them and see them pass (the slow test downloads about 2.9 GB).
- [ ] Step 5: commit.

### Task 2: convert and split

**Files:** extend `src/nmu/data/voc.py`. Create `tests/test_voc_prepare.py`. Outputs: `release/splits/train.txt`, `release/splits/val.txt`, `release/splits/test.txt`, `release/splits/SHA256SUMS`, `results/data_counts.csv`.

**Interfaces (fixed in `docs/PLAN.md` 3.1):**
- `CLASS_NAMES: list[str]`
- `prepare(force: bool = False) -> None`: download if needed, unpack, store images, write labels and side files, write the split lists and the counts. It does nothing when everything exists and `force` is false.
- `split_ids(name: str) -> list[str]`: `name` is `train`, `val`, `test` or `pool`. Reads `release/splits/`. Sorted list.
- `image_path(image_id: str) -> Path`
- `read_labels(image_id: str) -> np.ndarray`: shape (n, 5), columns class, x, y, w, h, float32. Shape (0, 5) when empty.

- [ ] Step 1: tests (marked `slow` where they need the real data):
  - `test_counts`: the four lists have 5,011 + 11,540 = 16,551 pool images, 1,655 validation, 14,896 training, 4,952 test.
  - `test_disjoint`: training, validation and test share no ID, and training plus validation equals the pool.
  - `test_split_deterministic`: running the split function twice gives identical lists and identical `SHA256SUMS`.
  - `test_no_content_leak`: no image file in the pool has the same SHA-1 as any test image.
  - `test_labels_valid`: every image has a label file. All classes are integers in 0 to 19. All coordinates are in [0, 1]. No label line comes from a difficult object (check against the side files of 50 random images and their XML).
  - `test_conversion_formula`: the Ultralytics conversion lives as code text inside `VOC.yaml`, not as an importable function. Copy its `convert_box` formula into `nmu.data.voc.convert_box(size, box)` with a comment that cites it. Test it on three hand-computed boxes (for example image size 500×375 and box xmin 48, xmax 195, ymin 240, ymax 371), to 1e-9.
  - `test_counts_csv`: `results/data_counts.csv` has one row per split with images, boxes and difficult boxes, plus one column per class.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement `prepare()` and the helpers.
- [ ] Step 4: run `pixi run python scripts/prepare_voc.py`, then the tests. Expected: all pass. Run the script a second time: it must finish in seconds and change no file.
- [ ] Step 5: commit (code, tests, `release/splits/`, `release/voc_sources.csv`, `results/data_counts.csv`).

### Task 3: dataset views

**Files:** create `src/nmu/views.py`, `tests/test_views.py`.

**Interfaces (fixed in `docs/PLAN.md` 3.1, extended here):**
- `make_view(view_id: str, image_ids: list[str], labels: dict[str, np.ndarray] | None = None, val_view: str = "val") -> Path`. It (re)builds `views/<view_id>/images/` with links to the images, writes `views/<view_id>/labels/` (the clean labels when `labels` is None, otherwise `labels[image_id]` for every ID, which must cover all IDs), and writes `views/<view_id>.yaml` with absolute paths: `train` = this view's images, `val` = the images of `val_view`, `names` = `CLASS_NAMES`, `nc: 20`. It deletes any stale `labels.cache` of that view. It returns the YAML path.
- `link_mode() -> str`: `"symlink"` or `"hardlink"`, whichever works on the data disk (tested once and cached).
- Also build the three base views in `prepare()`: `clean` (training split, clean labels), `val` and `test` (`val_view` set to themselves for `val` and `test`).

- [ ] Step 1: tests:
  - `test_view_files`: a view of 20 training images has 20 links and 20 label files, and the YAML lists the right folders.
  - `test_view_labels_used_by_ultralytics` (marked `slow`): make a view of 20 images whose labels are all set to class 7. Build the Ultralytics dataset for it (`ultralytics.data.build_yolo_dataset` or `YOLODataset` with the YAML). Every loaded class is 7, and the label cache file is inside the view folder.
  - `test_view_rebuild`: building the same view again with other labels replaces the labels and removes the old cache.
  - `test_link_mode`: `link_mode()` returns one of the two modes, and a link made in the data root opens the same bytes as the original image.
- [ ] Step 2: run them and see them fail.
- [ ] Step 3: implement `src/nmu/views.py`.
- [ ] Step 4: run `pixi run test` and the slow tests. Expected: all pass.
- [ ] Step 5: commit.

## Acceptance tests (the parent re-runs exactly these)

From the repository root, after `export PATH=$HOME/.pixi/bin:$PATH`:

```bash
pixi run python scripts/prepare_voc.py            # second run: fast, no changes
pixi run test
pixi run pytest -q -m slow tests/test_voc_download.py tests/test_voc_prepare.py tests/test_views.py
pixi run lint
sha256sum -c release/splits/SHA256SUMS
git grep -n "/run/media" -- ':!docs/modules' ; echo "exit=$?"   # must print exit=1
git status --short                                               # must be empty
```

You are done only when every test passes. Run them all and paste the full output into your report.

## Rules

- Talk to the team lead in very simple English: short sentences, few numbers.
- Never read or touch `private/`.
- All data goes under the data root. Never use a USB drive. Never write the data-root path into a tracked file.
- Check free space before the download (`df -h` on the data disk). Stop and tell the team lead if the data disk would drop below 15% free.
- Work on `main`. Commit locally. **Never push.**
- No "Co-Authored-By: Claude" or "Generated with Claude" lines.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged. `release/` holds only small text files.
- If something needs `sudo`, a login or any manual step, stop and tell the team lead exactly what to do.

## Closing step

0. Update `README.md`: in the module table, every link text must be exactly `Link` (house rule: links sit in their own last column, all labelled "Link"). Under "Reproduce", add one line with the data command `pixi run python scripts/prepare_voc.py` and what it does.
1. Write `docs/modules/M02_report.md`: what you built, the counts, the source used for each archive, the link mode found on the data disk, the full output of every acceptance test, and open issues.
2. Commit it.
3. Tell the team lead: "M02 is done. Go back to the parent session and say done."
