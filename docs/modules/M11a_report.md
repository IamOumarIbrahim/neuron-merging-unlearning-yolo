# M11a report: paper project, numbers and checks

The paper project is in `paper/`. Introduction, Related Work, Method and Setup are written. Results, Discussion and Conclusion are `\nmuTodo` placeholders of their planned length, and the abstract is a placeholder that passes the checks. Every number in the text comes from `paper/generated/numbers.tex`, which `scripts/paper_numbers.py` writes from the M09 CSV files. A number that does not exist yet prints as a bold `[?]`. `bash scripts/build_paper.sh` makes the numbers, the PDF and runs the checks. The PDF has 6 A4 pages and every draft check passes. Every acceptance test passes (output at the end). Nothing was pushed.

Commits: `499c5e3` (scripts, tests, fixtures), `6f46a6c` (paper, build script, check fixes), `e731c85` (relative path in the `paper_numbers` log), then this report.

## What was built

| File | Content |
|---|---|
| `paper/main.tex` | `\documentclass[conference,a4paper]{IEEEtran}`, title, three author blocks marked `% TODO team: author`, the section inputs, `IEEEtran.bst`. Fixed PDF date and ID, so a rebuild gives the same bytes. |
| `paper/macros.tex` | `\nmuMissing` (bold `[?]`), `\nmuTodo[lines]{text}` (a placeholder of the planned height, breakable across columns), `\nmuGraphic` (the figure PDF, or a framed "figure pending" box of the M10 width and height) |
| `paper/sections/*.tex` | One file per section, plus `floats.tex` with the table and the four figures |
| `paper/references.bib` | 22 entries, each checked at the source (table below) |
| `paper/acronyms.yaml` | Short forms with their long forms, and names that are not abbreviations (YOLOv8n, SCRUB, Fold-AR, ...) |
| `paper/generated/numbers.tex`, `table_headline.tex` | Written by `paper_numbers.py`. Committed so the paper builds without the data. |
| `paper/main.pdf` | The current build, committed |
| `scripts/paper_numbers.py` | CSV files to macros `\nmu<Name>` (letters only). Missing value: `\nmuMissing{name}`. Missing file: every value of it is missing, with a log line. Fixed rounding (points 1 decimal, ratios 2, p-values 3 or `<0.001`), a real minus sign, no `-0.0`. |
| `scripts/paper_check.py` | The writing and PDF checks below. Prints PASS or FAIL per check and the sentence-length report. Exit 1 on any failure. `--final` adds the placeholder checks. |
| `scripts/build_paper.sh` | Numbers, then `latexmk -pdf`, then the checks. Passes its arguments to `paper_check.py` (so `--final` works). |
| `tests/test_paper_numbers.py` | 11 tests: rounding, minus sign, missing value and file, letter-only names, hypotheses, setup counts, relapse, the table has macros only, same output twice, never reads the data root |
| `tests/test_paper_check.py` | 31 tests: every check passes on a clean fixture paper and fails on a broken copy, the PDF parsers, and real small PDFs built with pdflatex |
| `tests/fixtures/paper/` | Small result CSVs and a small clean paper |
| `.gitignore` | LaTeX build files under `paper/` |

### Checks

| Check | Rule | When |
|---|---|---|
| Semicolons | none in the text | always |
| Sentence length | mean at most 20 words, no sentence over 35 | always |
| Abbreviations | every short form defined as "long form (SHORT)" at first use, in reading order, abstract and body apart. No long form again after the definition. Unknown capital tokens fail. | always |
| Title | 8 to 13 words, no colon (no subtitle), no maths, no footnote | always |
| Abstract | 150 to 250 words, no maths, no citation, no footnote | always |
| Typed numbers | no digit in a sentence of `results.tex`, `discussion.tex` or `conclusion.tex`, except in a macro, `\ref` or `\cite` | always |
| Pages | at most 6 pages, A4 | always |
| Fonts | every font embedded (`pdffonts`) | always |
| Abbreviations (PDF) | the first use in the PDF text (`pdftotext -raw`) is the bracketed one, so a caption or table before the definition fails | always |
| LaTeX log | no overfull box over 1 pt, no undefined citation or reference | always |
| Placeholders | no `\nmuTodo`, no `\nmuMissing`, no used macro without a value, no pending figure, in the source and in the PDF | `--final` |

The last two rows of the always group (LaTeX log, A4) are extra checks I added. The prompt does not ask for them.

## Word counts against the budget

Words of the cleaned text (comments, maths, citations, references and labels removed), as `paper_check.py` counts them. One text line of a column holds about 9.6 words (measured on page 2 of this PDF). The placeholder sizes use that number.

| Section | Budget | Now | Note |
|---|---:|---:|---|
| Abstract | 180 | 175 | placeholder, M11b writes it |
| Introduction | 550 | 514 | |
| Related Work | 450 | 362 | cut for the page limit |
| Method | 900 | 902 | |
| Experimental Setup | 450 | 410 | |
| Captions (table and four figures) | not in the plan | 140 | |
| Results | 900 | about 880 | 128 words of todo text and 3 × 26 blank lines |
| Discussion | 350 | about 345 | 66 words of todo text and 29 blank lines |
| Conclusion | 120 | about 110 | 15 words of todo text and 10 blank lines |

The written sections have 2,188 words against 2,350 planned. With the placeholders the paper has about 3,800 words of text, plus 1 table, 4 figures and 22 references, in 6 pages. The last page is about 85% full, so M11b has almost no spare room (see open issues).

## References

Every entry is from spec Section 6 or 8. Each was checked with a web fetch of the source named in the table. DBLP blocked automated requests, so I used the arXiv API, Crossref, the NeurIPS proceedings, OpenReview and PyPI instead.

| Key | Spec row | Checked | Link | Difference to the spec |
|---|---|---|---|---|
| wang2025fold | M1 | authors, title, year, venue (arXiv comment: accepted at ICLR 2025) | https://arxiv.org/abs/2502.10216 | none |
| saukh2026cut | M2 | authors, title, year, venue (arXiv comment: accepted by ICLR 2026) | https://arxiv.org/abs/2602.18116 | none |
| kim2020neuron | M3 | authors, title, year, venue (arXiv comment: NeurIPS 2020) | https://arxiv.org/abs/2010.13160 | none |
| lee2025lbyl | M4 | authors, title, date (arXiv API) | https://arxiv.org/abs/2502.08474 | none, cited as a preprint |
| li2024autodfp | M5 | authors, title, date (arXiv API) | https://arxiv.org/abs/2403.08204 | none, cited as a preprint |
| hao2024manipulating | M7 | authors, title, journal, volume, issue, pages (Crossref) | https://doi.org/10.1109/TNNLS.2023.3298263 | spec gives no pages: vol. 35, no. 11, pp. 16831–16844 |
| liu2017slimming | M13 | authors, title, year, venue (arXiv comment: ICCV 2017) | https://arxiv.org/abs/1708.06519 | none |
| fang2023depgraph | M14 | authors, title, pages, DOI (Crossref) | https://doi.org/10.1109/CVPR52729.2023.01544 | spec gives no DOI or pages: pp. 16091–16101 |
| jordan2023repair | M15 | authors, title, venue (OpenReview: ICLR 2023) | https://arxiv.org/abs/2211.08403 | none |
| jani2023yolov5 | M17 | authors, title, date (arXiv API) | https://arxiv.org/abs/2307.11904 | none |
| kurmanji2023scrub | U1 | authors, title, venue (NeurIPS proceedings page), DOI (Crossref) | https://doi.org/10.52202/075280-0095 | spec gives no DOI |
| foster2024ssd | U2 | authors, title, venue (arXiv comment: AAAI 2024) | https://arxiv.org/abs/2308.07707 | none |
| goel2022adversarial | U5 | authors, title, first version 2022 (arXiv API) | https://arxiv.org/abs/2201.06640 | none, cited as a preprint |
| goel2024corrective | U6 | authors, title, venue (arXiv journal ref: TMLR 2024) | https://arxiv.org/abs/2402.14015 | none |
| sugiura2025mislabeled | U7 | authors, title, journal, volume, issue, pages (Crossref) | https://doi.org/10.1587/transinf.2024DAT0002 | spec says "listing only": now checked, E108-D(8):863–871 |
| zhao2024continual | U9 | authors, title, pages, DOI (Crossref) | https://doi.org/10.1109/CVPR52733.2024.02705 | spec gives no DOI or pages: pp. 28631–28642 |
| jia2023sparsity | U10 | authors, title, venue (arXiv comment: NeurIPS 2023 spotlight) | https://arxiv.org/abs/2304.04934 | none |
| zhang2025quant | U11 | authors, title, venue (arXiv comment: ICLR 2025) | https://arxiv.org/abs/2410.16454 | none |
| tai2026pruneforget | U12 | authors, title, date (arXiv API) | https://arxiv.org/abs/2609.32162 | none, cited as a preprint |
| schubert2024label | U15 | authors, title, pages, DOI (Crossref) | https://doi.org/10.1109/WACV57701.2024.00452 | spec gives no DOI or pages: pp. 4570–4579 |
| everingham2010voc | D1 | authors, title, journal, volume, issue, pages (Crossref) | https://doi.org/10.1007/s11263-009-0275-4 | Crossref gives 2009 (online first). The issue is 2010, vol. 88, no. 2, pp. 303–338, as in the spec. |
| ultralytics2026 | D2 | version 8.4.226, upload date, licence (PyPI) | https://pypi.org/project/ultralytics/ | none |

Checked but left out to save space (each passed the check, so they can come back): U16 Li et al. (the spec misses the co-author Socher), U8 COLUR (authors Sui, Hu, Cao, Naseem, Lai, Zhang, which the spec had not checked), M11 UDFC, U14 distillation, M18 Kuniya and Ohkubo, U13 pruning and forgetting, M8 RED.

## Sentence-length report

From the last build (`paper_check.py`, all text files in reading order):

```text
sentence length: 217 sentences, mean 12.3 words, longest 32 words. The 10 longest:
   32  sections/abstract.tex:14  Three result sentences from the final numbers: how close unlearning ge
   31  sections/method.tex:18  For each forget box we take the raw prediction before non-maximum supp
   29  sections/setup.tex:24  A memorization check gives the area under the curve (AUC) of the per-i
   27  sections/method.tex:39  Each method has four settings, tuned once per model and flip type on s
   27  sections/method.tex:40  The rule picks the lowest mean bad-class score on the forget boxes amo
   26  sections/introduction.tex:41  In a search of 4 December 2026 we found no paper that unlearns wrongly
   26  sections/related.tex:8  A later study shows that folding is a low-rank projection and pruning 
   26  sections/related.tex:30  Unlearned LLMs keep about a fifth of the forgotten knowledge at full p
   25  sections/introduction.tex:35  A study of neuron merging on YOLO, with model folding and Neuron Mergi
   24  sections/introduction.tex:25  We measure forgetting with the bad-label preference (BLP): the share o
```

## How I checked the pages

I rendered every page with `pdftoppm -png -r 100` in a temporary folder and looked at each one. Two columns, A4, title block on page 1, no text in the margins, the table at the top of the column on page 3, the three page-wide figures at the top of pages 4 and 5, the mechanism figure in the first column of page 5, references on page 6. The equation of the NM-SiLU fit puts its number on the next line (allowed by IEEEtran, costs one line). After the look I fixed one thing: bibtex printed "aGPL-3.0" in the Ultralytics entry, now braced.

## Open issues

### For the team

1. **Authors.** `paper/main.tex` has three placeholder author blocks (`% TODO team: author`). Names, affiliations and e-mails are the team's.
2. **The plan does not fit 6 pages.** About 3,900 words, 5 figures at the M10 sizes, a full-width table and about 25 references gave about 6.8 pages. To reach 6 pages I made these cuts. Please check them:
   - `fig_side_by_side` is left out. Its headline values are in the table. With it, the paper needs about one more column.
   - The headline table is one column wide: mAP50-95 and BLP with their 95% half-widths, and the time ratio, per model. TCR, AUC and parameters are not in the table. Their macros exist (`\nmu<Model><Row>Tcr`, `...Auc`, `...Params`) for the text.
   - 22 references instead of about 25. Seven checked entries were removed (list above).
   - Related Work has 362 words instead of 450.
3. **No spare room for M11b.** The last page is about 85% full with the placeholders at budget size. If the final Results run longer, or the figures come out taller than M10's boxes, the paper goes to 7 pages. M11b must stay within the budget, or drop `fig_mechanism` and give ρ in the text (M10 already says ρ goes in the text).
4. **Figures in the paper are boxes now.** No figure PDF exists yet (M10: no data). `\nmuGraphic` uses the M10 width and height, so the page count stays honest as long as M10 keeps those heights. `--final` fails until every figure exists.
5. **Most numbers are `[?]`.** 1,519 macros, 1,395 still missing, because the queue has not finished. Setup counts, retraining hours and the time ratios of the original and retraining rows are already real. When the CSV files change, `build_paper.sh` changes `paper/generated/*.tex` and `paper/main.pdf`, so commit them with the new results.

### Where the code and the spec differ, and what the paper says

| Topic | Spec | Code (source) | Paper |
|---|---|---|---|
| NM-SiLU threshold t | tuned | fixed at 0.1 (M06b_fix1) | "If their cosine similarity is at least 0.1" |
| Repair of NM-SiLU and BN-scale pruning | "the same repair variants as Fold" | `calib` on 512 retain images (M08b-2, decision 2) | Method says both recompute the BN statistics on 512 retain images |
| NM-SiLU intercept δ | moved into the next layer | `calib` overwrites the part of δ that went into BN running means (M08b-2, open issue 1) | Method says so in one sentence |
| NM-SiLU with α < 0 | not covered | channels with α < 0 in the SPPF group are dropped, not merged (M06b_fix1) | not mentioned (too detailed for 6 pages) |
| Fold-AR scale factor | data-free approximate REPAIR, N / sqrt(N + (N² − N) E) | the denominator is floored at 1, so a cluster of opposite channels cannot give an unbounded factor (`src/nmu/compress/fold.py`, `ar_factor`) | not mentioned (a guard, not a change of method) |
| Recovery data | retain set | block B (RQ1) recovers on the model's own training view, bad labels included (`configs/experiments/B.yaml`: "the owner in RQ1 does not know about the bad data"). Block C (RQ2) and the ratio rule recover on the retain view (`configs/experiments/C.yaml`). | Method, Orders: "on the retain set", right for RQ2. The compression caption says "on the retain set", because `fig_compression.R` keeps only retain-view recovery rows (M10). In block B only a retraining model's own view is its retain view, so for the original model the figure may show no recovered points. **M11b must check this against `curves_compression.csv` and fix either the caption or the M10 filter.** |

### Other

1. **pdflatex and `/tmp`.** A stale FUSE mount (`/tmp/FreeRDP.*`) makes pdflatex fail in any folder below a mode-700 folder in `/tmp`, such as pytest's `tmp_path`. The tests therefore build their small PDFs in `.pytest_cache/` of the repository (ignored by git). To clear the mount, the team lead can run `fusermount -u /tmp/FreeRDP.811496.0x55b6f8374fb0` (no sudo needed if it is your own mount).
2. **Typed numbers also in the Conclusion.** The prompt names Results and Discussion. The check also covers `conclusion.tex`, because its numbers are results too.
3. **PDF text order.** `pdftotext` in its default layout mode mixes lines across the two columns, which gave a false abbreviation failure. The check uses `pdftotext -raw`, which keeps the order of the content stream.
4. **Test order.** The scripts and their tests were written together, so most tests were not seen failing first. Every check test runs the check on a broken copy and asserts the failure, so each check is shown able to fail.
5. **`.gitignore` scope.** LaTeX build files are ignored only under `paper/`, so other `*.log` files in the repository are not hidden.

## Acceptance output

All seven commands exit with 0. `pixi run test` ran on commit `6f46a6c` while the one-line log change of `e731c85` was in the working tree. The other six ran on `e731c85`. Each block ends with the exit code. The last command shows only this report, which was not committed yet. After its commit `git status --short` is empty. Home paths are shortened to `~`.

```text
$ pixi run test
✨ Pixi task (test): pytest -q -m "not slow"
.......................................s................................ [ 14%]
........................................................................ [ 28%]
........................................................................ [ 42%]
........................................................................ [ 56%]
........................................................................ [ 71%]
........................................................................ [ 85%]
........................................................................ [ 99%]
...                                                                      [100%]
=============================== warnings summary ===============================
tests/test_compress_baselines.py: 9 warnings
tests/test_fold.py: 12 warnings
  ~/Code/Research/NeuronMerging/.pixi/envs/default/lib/python3.12/multiprocessing/popen_fork.py:66: DeprecationWarning: This process (pid=2078600) is multi-threaded, use of fork() may lead to deadlocks in the child.
    self.pid = os.fork()

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
506 passed, 1 skipped, 104 deselected, 21 warnings in 321.32s (0:05:21)
exit 0
```

```text
$ pixi run pytest -q tests/test_paper_numbers.py tests/test_paper_check.py
..........................................                               [100%]
42 passed in 6.37s
exit 0
```

```text
$ bash scripts/build_paper.sh
paper_numbers: 1519 numbers, 1395 missing (printed as [?]), written to paper/generated
Rc files read:
  NONE
Latexmk: This is Latexmk, John Collins, 15 June 2025. Version 4.87.
Latexmk: Nothing to do for 'main.tex'.
Latexmk: All targets (main.pdf) are up-to-date

sentence length: 217 sentences, mean 12.3 words, longest 32 words. The 10 longest:
   32  sections/abstract.tex:14  Three result sentences from the final numbers: how close unlearning ge
   31  sections/method.tex:18  For each forget box we take the raw prediction before non-maximum supp
   29  sections/setup.tex:24  A memorization check gives the area under the curve (AUC) of the per-i
   27  sections/method.tex:39  Each method has four settings, tuned once per model and flip type on s
   27  sections/method.tex:40  The rule picks the lowest mean bad-class score on the forget boxes amo
   26  sections/introduction.tex:41  In a search of 4 December 2026 we found no paper that unlearns wrongly
   26  sections/related.tex:8  A later study shows that folding is a low-rank projection and pruning 
   26  sections/related.tex:30  Unlearned LLMs keep about a fifth of the forgotten knowledge at full p
   25  sections/introduction.tex:35  A study of neuron merging on YOLO, with model folding and Neuron Mergi
   24  sections/introduction.tex:25  We measure forgetting with the bad-label preference (BLP): the share o
PASS semicolons
PASS sentence length
PASS abbreviations
PASS title
PASS abstract
PASS typed numbers
PASS pages
PASS fonts
PASS abbreviations (PDF)
PASS latex log
paper_check (draft): 10 passed, 0 failed
exit 0
```

```text
$ pdfinfo paper/main.pdf | grep -E "Pages|Page size"
Pages:           6
Page size:       595.276 x 841.89 pts (A4)
exit 0
```

```text
$ grep -rn "TODO team" paper/main.tex
paper/main.tex:23:\IEEEauthorblockN{Author One}% TODO team: author
paper/main.tex:27:\IEEEauthorblockN{Author Two}% TODO team: author
paper/main.tex:31:\IEEEauthorblockN{Author Three}% TODO team: author
exit 0
```

```text
$ pixi run lint
✨ Pixi task (lint): ruff check src tests scripts
All checks passed!
exit 0
```

```text
$ git status --short
?? docs/modules/M11a_report.md
exit 0
```
