# M02 report: PASCAL VOC data and dataset views

Status: done. Four code commits plus this report. Nothing pushed.

## What I built

| File | What it is |
|---|---|
| `src/nmu/data/voc.py` | Download (resume, size check, SHA-256, fallback), unpack, convert, split, `prepare()`, `split_ids()`, `image_path()`, `read_labels()`, `convert_box()`, `CLASS_NAMES` |
| `src/nmu/views.py` | `make_view()`, `link_mode()`, base views `clean`, `val`, `test` |
| `scripts/prepare_voc.py` | One command: download, convert, split, build base views |
| `tests/test_voc_download.py`, `tests/test_voc_prepare.py`, `tests/test_views.py` | Fast tests and slow tests on the real data |
| `release/voc_sources.csv` | Archive, source used, bytes, SHA-256 |
| `release/splits/` | `pool.txt`, `train.txt`, `val.txt`, `test.txt`, `SHA256SUMS` |
| `results/data_counts.csv` | Images, boxes, difficult boxes, boxes per class, for train, val, test |

I also fixed `.gitignore`. The old rule `data/` hid `src/nmu/data/`. It is now `/data/`.
README: all link texts are `Link`; one line with the data command was added.

## Counts

| List | Images |
|---|---|
| VOC2007 trainval | 5,011 |
| VOC2012 trainval | 11,540 |
| Pool | 16,551 |
| Train | 14,896 |
| Validation | 1,655 |
| Test (VOC2007 test) | 4,952 |

All counts matched the expected values. Boxes (difficult removed): train 36,033, val 4,025, test 12,032. Difficult boxes: 6,450, 715, 2,944.

## Sources

All three archives came from the official site (the redirect to the Oxford mirror). The fallback was not needed. Sizes and SHA-256 are in `release/voc_sources.csv`.

## Link mode

The data disk is NTFS (`ntfs3`). Symbolic links work. `link_mode()` returns `symlink`. Hard links also work, so the second choice is available. Views never copy images.

## Review-focus cases

1. Truncated download: a wrong-size file is deleted and fetched again. A `.part` file is resumed (HTTP Range) or restarted. The size is checked against the table and the final file is never kept if the size is wrong. SHA-256 is stored in a small `.json` next to each archive. Tests: `test_sizes_checked`, `test_wrong_size_after_download_is_error`, `test_fallback_used_and_logged`.
2. NTFS links: `link_mode()` tries symlink, then hard link, then stops with a clear message. There is no copy.
3. Ultralytics labels: `test_view_labels_used_by_ultralytics` builds a view where all classes are 7. Ultralytics loads class 7 only, and the cache file is `views/<view_id>/labels.cache`.
4. Leak: `test_no_content_leak` compares SHA-1 of every pool image with every test image. No match.
5. Second run of `prepare`: finishes in about 1 s, changes no file. `test_prepare_twice_changes_nothing` and `sha256sum -c` check it.

## Acceptance test output

```
$ pixi run python scripts/prepare_voc.py   # second run
VOC is ready.
pixi run python scripts/prepare_voc.py  1.29s user 0.11s system 220% cpu 0.637 total

$ pixi run test
✨ Pixi task (test): pytest -q -m "not slow"
..........................................                               [100%]
42 passed, 19 deselected in 2.56s

$ pixi run pytest -q -m slow tests/test_voc_download.py tests/test_voc_prepare.py tests/test_views.py
..................                                                       [100%]
18 passed, 10 deselected in 10.97s

$ pixi run lint
✨ Pixi task (lint): ruff check src tests scripts
All checks passed!

$ sha256sum -c release/splits/SHA256SUMS
release/splits/pool.txt: OK
release/splits/train.txt: OK
release/splits/val.txt: OK
release/splits/test.txt: OK

$ git grep -n "/run/media" -- ":!docs/modules" ; echo "exit=$?"
exit=1
$ git status --short   # before committing this report
?? docs/modules/M02_report.md
```

## Open issues

- The fallback (Ultralytics zip) is tested only with a fake downloader. It was never used for real.
- The code for conversion and splits (Task 2) sits in the same file as the download code, so it is in the first commit. The tests and outputs of Task 2 are in the second commit.
- Boxes keep the Ultralytics rule (subtract 1). The test only checks that class, x, y, w, h are in [0, 1]. It passes for all 21,503 images.
