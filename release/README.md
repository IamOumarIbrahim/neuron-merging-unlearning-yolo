# Release files

Small text files that fix the data of the study: the splits, the wrong class labels ("bad labels") and the class pairs. They hold no images. Licence: CC BY 4.0, see `LICENSE.md`. The rules are in `docs/STUDY_SPEC.md`, Section 7.

Image IDs are `voc07_<id>` (PASCAL VOC 2007) or `voc12_<id>` (PASCAL VOC 2012). Class numbers follow the Ultralytics VOC order: 0 = aeroplane, 1 = bicycle, ..., 19 = tvmonitor. Boxes are YOLO format: centre x, centre y, width and height, divided by the image size. "Difficult" objects are not used.

## Files

| File | What it is |
|---|---|
| `voc_sources.csv` | The three VOC archives: where they came from, size and SHA-256 |
| `splits/pool.txt`, `splits/train.txt`, `splits/val.txt`, `splits/test.txt` | Split lists: the training pool (VOC2007 and VOC2012 trainval), the training split (90% of the pool), the validation split (10%, seed 0) and the test split (VOC2007 test) |
| `splits/SHA256SUMS` | Checksums of the split lists |
| `flips/<flip set>/forget_ids.txt` | The forget set: training images whose boxes all got a bad label. One image ID per line, sorted |
| `flips/<flip set>/bad_labels.csv` | One row per box of every forget image: `image_id, box_index, cls_true, cls_bad, x, y, w, h`. `box_index` counts the boxes of the image from 0, in the order of the clean label file. `cls_true` is the correct class, `cls_bad` the bad class. The box is unchanged, written with 6 decimals |
| `flips/control_<type>_s<seed>/image_ids.txt` and `bad_labels.csv` | Control set: every validation image with at least one box, flipped by the same rule. Used only to measure memorisation, never for training |
| `flips/retain_r<rate>_s<seed>.txt` | Retain set: the training split minus the forget set. One image ID per line, sorted |
| `flips/SHA256SUMS` | Checksums of every file under `flips/` |
| `partner_map.json` | The 10 class pairs for class-confusion flips: `pairs`, `map` (class to bad class), `source_run` (the model the pairs come from), `confusion_csv`, and the validation settings |
| `partner_confusion.csv` | The 20 x 20 confusion counts the pairs were built from. Rows are the predicted class, columns the true class |

## Names

A flip set is named `<type>_r<rate>_s<seed>`, for example `confusion_r10_s3`.

- `<type>` is `uniform` (each box gets one of the 19 other classes at random) or `confusion` (each box of class c gets the class that c is paired with in `partner_map.json`).
- `<rate>` is the share of training images in the forget set, in percent, two digits: `05`, `10` or `20`.
- `<seed>` is the random seed.

For one seed, the 5% forget set lies inside the 10% set, which lies inside the 20% set. Both types use the same images for the same rate and seed.

## Rebuild

From the repository root, with the data prepared (`scripts/prepare_voc.py`):

```
pixi run python scripts/make_flips.py --all
pixi run python scripts/make_flips.py --flip-id uniform_r05_s0
sha256sum -c release/flips/SHA256SUMS
```

`--all` makes every set of the study. `--flip-id` makes one set. Both also build the dataset views on the data disk. A second run changes no file. The class-confusion sets need `partner_map.json` first. It is built from the trained clean model:

```
pixi run python scripts/build_partner_map.py --weights <path to last.pt> --source-run <run id>
```
