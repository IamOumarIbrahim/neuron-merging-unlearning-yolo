# M03 report: bad-label generator, forget and retain sets

Status: done. Three code commits plus this report. Nothing pushed.

## What I built

| File | What it is |
|---|---|
| `src/nmu/flips.py` | `FlipSet`, `make_flipset`, `make_control`, `retain_ids`, `flip_labels`, `build_partner_map`, `load_partner_map`, `write_release`, `load_flipset`, plus helpers (below) |
| `src/nmu/views.py` | New: `view_matches()` and `ensure_view()`. `make_view()` is unchanged in behaviour (its YAML text moved into `_yaml_text()`) |
| `scripts/make_flips.py` | `--all` or `--flip-id <id>`: release files, checksums and views |
| `scripts/build_partner_map.py` | Validation on the `val` view, confusion matrix, `partner_map.json`, `partner_confusion.csv`, prints the 10 pairs |
| `tests/test_partner_map.py`, `tests/test_flips.py`, `tests/test_release_views.py`, `tests/synthetic.py` | Tests. Most tests run twice: on synthetic data (fast) and on real VOC (slow) |
| `release/flips/` | 9 uniform sets, 11 retain lists, 5 uniform control sets, `SHA256SUMS` |
| `release/LICENSE.md`, `release/README.md` | CC BY 4.0 note, and what each file is and how to rebuild it |
| `README.md` | One paragraph on the bad-label command |

Helpers added to `nmu.flips` (the fixed interface is unchanged): `Source` and `voc_source()` (split lists and clean labels, read-only), `n_forget`, `select_forget`, `flip_id`, `parse_flip_id`, `retain_id`, `parse_retain_id`, `study_flip_ids`, `study_retain`, `study_controls`, `write_partner_map`, `write_retain`, `write_checksums`, `flips_dir`, `build_views`, `build_retain_view`. `make_flipset`, `make_control`, `retain_ids` and `flip_labels` take an optional keyword `source=` (default: the real VOC data), so the same code runs on synthetic data in fast tests. `load_flipset` also takes a folder path (the folder must be named after the flip ID).

## How the rules are kept

- Selection, uniform flips and control flips follow the M03 table word by word. Two tests re-implement the rules by hand (`test_selection_by_hand`, `test_uniform_rule_by_hand`) and compare.
- `n_f` is computed with whole numbers: `(percent × N + 50) // 100`. No float rounding.
- `FlipSet` refuses to exist if any box keeps its class, if rows are not sorted, if a box number is missing, or if the rows do not cover exactly the forget images.
- `flip_labels` checks every image against the clean labels (right split, same box count, same true class, box within 1e-6). The views always use the clean boxes, exactly. `bad_labels.csv` keeps boxes with 6 decimals, for people who use the release without our code.
- `load_flipset` checks the files against `release/flips/SHA256SUMS`. A file edited by hand gives an error.
- Floats in `bad_labels.csv` are read back with Python `float()`, so a file round-trips bit for bit. (pandas 3 deprecated its exact-parse option.)

## Set sizes

All 14,896 training images and all 1,655 validation images have at least one box, so on VOC every image is eligible. (The eligibility rule is still tested on synthetic data with empty images.)

| Flip set | Forget images | Bad boxes |
|---|---|---|
| `uniform_r05_s0` | 745 | 1,823 |
| `uniform_r05_s1` | 745 | 1,841 |
| `uniform_r05_s2` | 745 | 1,717 |
| `uniform_r10_s0` | 1,490 | 3,610 |
| `uniform_r10_s1` | 1,490 | 3,650 |
| `uniform_r10_s2` | 1,490 | 3,502 |
| `uniform_r20_s0` | 2,979 | 7,209 |
| `uniform_r20_s1` | 2,979 | 7,169 |
| `uniform_r20_s2` | 2,979 | 7,221 |

The class-confusion sets use the same images, so they will have the same image and box counts (for example `confusion_r10_s0`: 1,490 images, 3,610 boxes). `confusion_r10_s3` and `confusion_r10_s4` wait for the partner map, like the other class-confusion sets.

| Retain set | Images |
|---|---|
| `retain_r05_s0`, `_s1`, `_s2` | 14,151 each |
| `retain_r10_s0` to `_s4` | 13,406 each |
| `retain_r20_s0`, `_s1`, `_s2` | 11,917 each |

| Control set | Images | Bad boxes |
|---|---|---|
| `control_uniform_s0` to `_s4` | 1,655 each | 4,025 each |
| `control_confusion_s0` to `_s4` | waiting for the partner map | |

Other facts: seeds 0 and 1 at 10% share 153 of 1,490 images (about 10%, as expected for independent draws). In `uniform_r20_s0` all 20 true classes have at least 100 boxes. Each covers all 19 other classes. The smallest chi-square p-value is 0.063.

Views on the data disk now: 9 × 3 flip-set views, 11 retain views, 5 control views. A first `--all` took about 90 s. A second run took about 45 s and changed nothing.

## Review-focus cases

1. **A forget box keeps its class.** The uniform rule draws from 19 values and skips the true class. `FlipSet` itself refuses any row with `cls_bad == cls_true`. `test_every_box_changes` checks all 20 study sets and 10 control sets, on real and synthetic data, and that every box of every forget image has a row.
2. **Types or rates pick different images.** Selection uses its own random stream (`[seed, 0]`) and never sees the flip type. `test_types_share_images`, `test_nested_rates` and `test_selection_by_hand` check it. `make_flips.py --all` checks it again at the end of every run.
3. **Validation or test images in a forget or retain set.** Forget and retain sets come only from `source.train`. Controls come only from `source.val`. `Source` refuses overlapping splits. `test_partition` checks it, and `flip_labels` refuses an image from the wrong split.
4. **Old `labels.cache` after a change.** `make_view` deletes the whole view folder, cache included. `test_changed_labels_not_served_from_old_cache` builds a view, lets Ultralytics cache it, rebuilds it with other classes whose label files keep exactly the same byte size, and checks that Ultralytics loads the new classes. `test_view_labels` checks that Ultralytics loads the bad classes from `forget_bad_uniform_r05_s0`.
5. **Second run gives other files.** Nothing depends on time or on dict order. Files are written only when their bytes differ, so a second run touches no file (same modification times). Views are checked file by file (`ensure_view`) and kept when right, so a run that is training on a view is not disturbed. `test_release_bytes_stable` and `test_view_kept_when_unchanged` check it, and the acceptance run below shows "no change".

## Acceptance test output

Run after the three code commits.

```
$ pixi run test
✨ Pixi task (test): pytest -q -m "not slow"
........................................................................ [ 80%]
..................                                                       [100%]
90 passed, 39 deselected in 4.96s

$ pixi run pytest -q -m slow tests/test_partner_map.py tests/test_flips.py tests/test_release_views.py
....................                                                     [100%]
20 passed, 48 deselected in 31.45s

$ pixi run python scripts/make_flips.py --all      # second run: no file changes
uniform_r05_s0: 745 images, 1823 bad boxes, views: 0 built, 3 unchanged
uniform_r05_s1: 745 images, 1841 bad boxes, views: 0 built, 3 unchanged
uniform_r05_s2: 745 images, 1717 bad boxes, views: 0 built, 3 unchanged
uniform_r10_s0: 1490 images, 3610 bad boxes, views: 0 built, 3 unchanged
uniform_r10_s1: 1490 images, 3650 bad boxes, views: 0 built, 3 unchanged
uniform_r10_s2: 1490 images, 3502 bad boxes, views: 0 built, 3 unchanged
uniform_r20_s0: 2979 images, 7209 bad boxes, views: 0 built, 3 unchanged
uniform_r20_s1: 2979 images, 7169 bad boxes, views: 0 built, 3 unchanged
uniform_r20_s2: 2979 images, 7221 bad boxes, views: 0 built, 3 unchanged
retain_r05_s0: 14151 images, views: 0 built, 1 unchanged
retain_r05_s1: 14151 images, views: 0 built, 1 unchanged
retain_r05_s2: 14151 images, views: 0 built, 1 unchanged
retain_r10_s0: 13406 images, views: 0 built, 1 unchanged
retain_r10_s1: 13406 images, views: 0 built, 1 unchanged
retain_r10_s2: 13406 images, views: 0 built, 1 unchanged
retain_r20_s0: 11917 images, views: 0 built, 1 unchanged
retain_r20_s1: 11917 images, views: 0 built, 1 unchanged
retain_r20_s2: 11917 images, views: 0 built, 1 unchanged
retain_r10_s3: 13406 images, views: 0 built, 1 unchanged
retain_r10_s4: 13406 images, views: 0 built, 1 unchanged
control_uniform_s0: 1655 images, 4025 bad boxes, views: 0 built, 1 unchanged
control_uniform_s1: 1655 images, 4025 bad boxes, views: 0 built, 1 unchanged
control_uniform_s2: 1655 images, 4025 bad boxes, views: 0 built, 1 unchanged
control_uniform_s3: 1655 images, 4025 bad boxes, views: 0 built, 1 unchanged
control_uniform_s4: 1655 images, 4025 bad boxes, views: 0 built, 1 unchanged
release/flips/: no change.
The class-confusion sets wait for release/partner_map.json: build it with scripts/build_partner_map.py, then run this script again.

$ sha256sum -c release/flips/SHA256SUMS | grep -v ': OK$' ; echo "exit=$?"
exit=1

$ pixi run lint
✨ Pixi task (lint): ruff check src tests scripts
All checks passed!

$ git status --short
(end of git status)
```

The slow run includes `test_partner_script`: it trains YOLOv8n for 1 epoch on 32 images at `imgsz=320`, runs `scripts/build_partner_map.py` into a temporary folder, and checks the JSON (10 pairs, all 20 classes). It removes its temporary view and validation plots.

## Open issues

1. **Confidence threshold of the partner map.** Ultralytics fills the confusion matrix with the validation confidence threshold, which is 0.001 by default. I kept the default, because the prompt says "run Ultralytics validation". The other common choice is 0.25. With 0.001, more weak matches count, so weak pairs may change. Strong pairs (for example cat and dog) should not. The script has `--conf` to change it. The value used is saved in `partner_map.json`. The parent should decide before E1.
2. **Extra key in `partner_map.json`.** Besides `pairs`, `map`, `source_run` and `confusion_csv`, the file has `validation` (view, confidence, IoU 0.5, image size, Ultralytics version). This makes the pairs reproducible. Remove it if the parent wants the exact format.
3. **Checksums.** `release/flips/SHA256SUMS` covers `release/flips/` only, as the prompt says. `partner_map.json` and `partner_confusion.csv` have no checksum file.
4. **Spec Section 7.2 lists `retain_ids.txt` per set and `val_ids.txt`.** I followed the M03 file table: retain lists are `release/flips/retain_r<rate>_s<seed>.txt`, and the validation list is `release/splits/val.txt`. Each control `image_ids.txt` is identical to `release/splits/val.txt`, because every validation image has a box.
5. **Bad classes do not nest across rates.** Images nest (5% inside 10% inside 20%), but the uniform draws run over the forget set of each rate, so one image can get different bad classes at 5% and at 10%. This is what the rule says. It does not affect retraining, which uses only the retain set.
6. **Size of `release/`.** `release/flips/` is about 6 MB now and will be about 9 MB with the class-confusion sets. Most of it is the 11 retain lists. Every file is below 300 KB.
7. **`ensure_view` trusts an existing `labels.cache` when every label file is byte-identical.** Ultralytics also checks file sizes and modification times in its cache hash.
