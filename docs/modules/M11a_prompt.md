# M11a: paper skeleton, generated numbers and writing checks

You are a **child session**. You build one module, test it, commit it locally, and stop. A separate parent session checks your work and pushes it. Do not push.

## The project in 5 lines

1. Study: remove the effect of wrong class labels from trained YOLO detectors (unlearning), and shrink them by merging similar channels (neuron merging). Three questions: side by side (RQ1), order (RQ2), relapse (RQ3).
2. Data: PASCAL VOC. Models: Ultralytics YOLOv8n and YOLO11n. Headline setting: class-confusion flips at 10%, 5 seeds.
3. Venue: ATiGB 2027, Track 1. At most 6 pages **including references**, IEEE conference format, A4, two columns. No subtitle, and no symbols, maths or footnotes in the title or abstract. Paper due 30 March 2027.
4. Design: `docs/STUDY_SPEC.md` (read Sections 1 to 6, 9, 11, 12, 13, 15 and 18.0 carefully). Results: the CSV files of M09 (`docs/modules/M09_report.md`). Figures: M10 (`docs/modules/M10_report.md`).
5. Repository: `~/Code/Research/NeuronMerging`, public on GitHub as `neuron-merging-unlearning-yolo`, branch `main`.

## Why the paper is split in two modules

The queue still runs until about 24 December 2026, so most results do not exist yet. **M11a (this module)** builds everything that does not depend on the outcome: the LaTeX project, the generated numbers and tables, the writing checks, and the sections Introduction, Related Work, Method and Experimental Setup. **M11b** (a later module, after the queue ends) writes Results, Discussion, Conclusion and the final abstract from the real numbers, and runs the claims check.

## Your task

1. A LaTeX project in `paper/` that builds a PDF with the official IEEEtran class (`\documentclass[conference,a4paper]{IEEEtran}`, installed on this PC).
2. Every result number in the paper comes from a generated file. **No result number is typed by hand in any `.tex` file.**
3. Writing checks as a script, run in the build.
4. Full text of Introduction, Related Work, Method and Experimental Setup. Placeholders for the rest.

**Out of scope:** Results and Discussion prose, the final abstract, any change to `src/`, `figures/*.R`, `configs/`, the root `pixi.toml` and `pixi.lock`, and the M09 CSV files.

## Files

| File | Content |
|---|---|
| `paper/main.tex` | The paper. Title: spec Section 1, option 1. Author block with placeholders only: `Author One`, `Affiliation`, `email@example.com`, three authors, each marked `% TODO team: author`. The team fills it by hand. |
| `paper/sections/*.tex` | One file per section |
| `paper/references.bib` | Only papers from spec Section 6 that the text cites. See "References". |
| `paper/acronyms.yaml` | Every abbreviation the paper uses: short form, long form. Names that are not abbreviations here (YOLO, PASCAL VOC, IEEE) are listed under `names`. |
| `paper/generated/numbers.tex` | Written by `scripts/paper_numbers.py`. One macro per number (`\newcommand{\nmuHOneOneFTgap}{0.4}` style, letters only in names). |
| `paper/generated/table_headline.tex` | Written by the same script from `results/headline_yolov8n.csv` and `results/headline_yolo11n.csv`: the spec Section 11 table, cut to fit one column or one page width. |
| `scripts/paper_numbers.py` | Reads `results/*.csv` only (never the data root) and writes `paper/generated/`. A missing value becomes `\nmuMissing{<name>}`, which prints a bold `[?]`. Rounding: one decimal for points, two for ratios and AUC. |
| `scripts/paper_check.py` | The writing checks (below). Exit 1 on any failure. `--final` adds the checks that must pass only at submission. |
| `scripts/build_paper.sh` | Runs `paper_numbers.py`, then `latexmk -pdf`, then `paper_check.py`. Output `paper/main.pdf`. |
| `tests/test_paper_numbers.py`, `tests/test_paper_check.py` | Tests with small fixture CSV files and small fixture `.tex` files |

Figures: `\includegraphics` from `../figures/<name>.pdf` (`fig_side_by_side`, `fig_compression`, `fig_order`, `fig_relapse`, `fig_mechanism`, widths in `docs/modules/M10_report.md`). Write each caption now, as one or two short sentences built from the caption notes in `M10_report.md`. Captions are black and not italic (the IEEEtran default). When a PDF does not exist yet, a macro draws a framed box of the right width with the text "figure pending: <name>". `--final` fails on any pending figure.

## Writing checks (`scripts/paper_check.py`)

Run on the `.tex` source with comments, maths, `\cite`, `\ref`, labels and the generated files stripped, and on the page count of the PDF.

| Check | Rule | Mode |
|---|---|---|
| Pages | `pdfinfo` page count ≤ 6 | always |
| Semicolons | none in the text | always |
| Sentence length | mean ≤ 20 words, none over 35 words. Print a report: mean, the 10 longest sentences with their file and line. | always |
| Abbreviations | every all-capital token of 2 or more letters (with optional digits or a lower-case plural `s`) is in `acronyms.yaml`. Its first use in reading order (abstract, then sections in `\input` order) is the long form followed by the short form in brackets. After that, only the short form. Abstract and body each define their own, as IEEE expects. | always |
| Title | no colon, 8 to 13 words, no maths, no footnote | always |
| Abstract | no maths, no footnote, no citation, 150 to 250 words | always |
| Typed numbers | no digit inside a sentence of the Results and Discussion files except inside a generated macro, a `\ref` or a `\cite` (setup numbers such as "5 seeds" live in Method and Setup) | always |
| Placeholders | no `\nmuMissing`, no `\nmuTodo`, no "figure pending" | `--final` only |
| Fonts | `pdffonts`: every font embedded | always |

## Word budget (6 pages with references, two columns)

About 3,900 words of text, 4 to 5 figures, 1 or 2 tables and about 25 references. Plan:

| Section | Words | Written in |
|---|---:|---|
| Abstract | 180 | M11b (now a placeholder that passes the checks) |
| Introduction (problem, gap, three questions, contributions) | 550 | M11a |
| Related Work (merging and compression, unlearning and corrective unlearning, unlearning with compression) | 450 | M11a |
| Method (bad-label protocol and BLP, unlearning methods, Fold and NM-SiLU on YOLO with coupled channels, orders, relapse) | 900 | M11a |
| Experimental Setup (data, models, training, seeds, metrics, statistics, compute) | 450 | M11a |
| Results (RQ1, RQ2, RQ3) | 900 | M11b |
| Discussion and Limitations | 350 | M11b |
| Conclusion | 120 | M11b |

The spec says the paper shows the headline setting and the key figures. Everything else goes to the repository. Write the Method so a reader can rebuild it: the NM-SiLU fit with the intercept moved into the next layer (spec Section 9.4), relapse (Section 9.8) and BLP (Section 11) each get one numbered display equation. Report what the code does, not what the spec planned: where `docs/modules/M06b_fix1_report.md`, `M08b-2_report.md` or `M09_report.md` record a change (for example the BatchNorm recalibration on 512 retain images for NM-SiLU and BN-scale pruning), the paper follows the code.

## References

- Cite only papers listed in spec Section 6 or Section 8 (models and data). Never add a paper that is not there.
- For every entry, check the authors, title, venue, year and DOI or arXiv ID against the publisher page or arXiv with a web fetch. Write in `docs/modules/M11a_report.md` a table: key, what you checked, link, and any difference to the spec. An entry you cannot check stays out.
- Entries marked "listing only" or "not re-checked" in the spec are cited only if your check succeeds.
- Use `IEEEtran.bst`.

## Writing style

- Plain words, short sentences, active voice. One name per thing, used throughout (the spec's names: BLP, relapse, Fold-AR, NM-SiLU, BN-scale pruning, retraining, unlearn-then-merge, merge-then-unlearn, retrain-then-merge).
- No semicolons. No "novel", "significant" (unless a test result), "state-of-the-art" or "to the best of our knowledge".
- Claims about prior work only as the spec's "Claim" column states them, with the citation. Say plainly what is known (spec Section 5: relapse after quantization is known for LLMs, compress-first for classifiers).
- Leave Results, Discussion and Conclusion as headings with one `\nmuTodo{...}` line each, naming what M11b writes there.

## Review focus

1. A number typed by hand drifts from the CSV files. The typed-number check and the generated macros prevent it. Test both.
2. A missing result silently prints as 0 or as an empty string. It must print `[?]` and fail `--final`.
3. A citation is wrong (author order, year, venue). Check every one at the source.
4. The page count passes now but cannot pass with results. Keep the placeholder sections at their budget size (fill them with `\nmuTodo` boxes of about the right height) so the page count is honest today.
5. The abbreviation check passes on the source but the PDF shows the short form first because a figure caption or table comes earlier in reading order. Check captions in reading order too.

## Tasks

### Task 1: numbers and checks

**Files:** `scripts/paper_numbers.py`, `scripts/paper_check.py`, their tests and fixtures.

- [ ] Step 1: tests: a fixture CSV value appears rounded in `numbers.tex`, a missing value gives `\nmuMissing`, every check fails on a fixture that breaks it and passes on a clean one, `--final` fails on a placeholder.
- [ ] Step 2: run and see them fail. Step 3: implement. Step 4: run and see them pass. Step 5: commit.

### Task 2: the LaTeX project and the text

**Files:** `paper/`, `scripts/build_paper.sh`.

- [ ] Step 1: build the skeleton and check that `scripts/build_paper.sh` builds `paper/main.pdf`.
- [ ] Step 2: check and write `references.bib`.
- [ ] Step 3: write Introduction, Related Work, Method and Experimental Setup.
- [ ] Step 4: build, render every page to PNG (`pdftoppm -png -r 100`, in a temporary folder) and look at each page yourself: two columns, A4, no overfull box in the margin, figures and tables placed, nothing over 6 pages.
- [ ] Step 5: commit (sources, generated files, and `paper/main.pdf`).

## Acceptance tests (the parent re-runs exactly these)

```bash
pixi run test
pixi run pytest -q tests/test_paper_numbers.py tests/test_paper_check.py
bash scripts/build_paper.sh           # builds and runs the checks (not --final)
pdfinfo paper/main.pdf | grep -E "Pages|Page size"
grep -rn "TODO team" paper/main.tex   # the author placeholders are there
pixi run lint
git status --short                    # must be empty
```

You are done only when every test passes. Run them all and paste the full output into your report.

## Rules

- Talk to the team lead in very simple English: short sentences, few numbers.
- Never read or touch `private/`.
- Never write the data-root path into a tracked file.
- Every number in the paper comes from a logged run, through the generated files. Never invent a result.
- Work on `main`. Commit locally. **Never push.**
- No "Co-Authored-By: Claude" or "Generated with Claude" lines.
- Before every commit, run `git status` and check that nothing from `private/`, no dataset, no weights and no run output is staged. LaTeX build files (`*.aux`, `*.log`, `*.fdb_latexmk`, `*.fls`, `*.bbl`, `*.blg`, `*.out`) go in `.gitignore`.
- If something needs `sudo`, a login or any manual step, stop and tell the team lead exactly what to do.
- The parent session is "NeuronMerging parent session". You may message it with a design question if you are blocked.
- The queue runs and imports the working tree. Do not change any code it imports, nor the root `pixi.toml` or `pixi.lock`.

## Closing step

1. Write `docs/modules/M11a_report.md`: what you built, the section word counts against the budget, the reference check table, the sentence-length report, the full output of every acceptance test, and open issues (including every place where the code and the spec differ and what the paper says).
2. Commit it.
3. Do not message the parent session at the end. It is told automatically when your turn ends. End your final message with the last commit hash and whether every acceptance test passed. Do not end a turn while background tests still run.
