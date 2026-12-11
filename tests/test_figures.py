"""M10: the R figure scripts in ``figures/`` on small synthetic M09 CSV files.

The fixtures in ``tests/fixtures/figures/`` have the exact M09 columns, 2 models, all four
unlearning methods and every compression variant the figures use, plus rows the figures must
leave out (other rates, flip types, variants and recovery views).
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import pytest

from figures_helpers import (
    FIXTURES,
    ROOT,
    figures_env,
    fonts,
    page_sizes,
    run_figures_env,
    run_script,
)

pytestmark = pytest.mark.skipif(
    shutil.which("pixi") is None or shutil.which("pdfinfo") is None
    or shutil.which("pdffonts") is None, reason="pixi or poppler-utils missing",
)  # fmt: skip

# Figure -> (width in inches, input files).
FIGURES = {
    "side_by_side": (3.5, ["curves_forget_time.csv"]),
    "compression": (7.16, ["curves_compression.csv"]),
    "order": (7.16, ["curves_order.csv"]),
    "relapse": (7.16, ["curves_relapse_p.csv", "curves_relapse_g.csv"]),
    "mechanism": (3.5, ["mechanism.csv"]),
}
# The value column each input needs besides the group columns.
VALUE_COLUMN = {"mechanism.csv": "relapse"}

# The team's palette (prompt M10, house rules).
METHOD_COLOURS = {"ft": "#E69F00", "neggrad_plus": "#56B4E9", "scrub": "#009E73",
                  "ssd": "#D55E00"}  # fmt: skip
VARIANT_COLOURS = {"fold-ar": "#0072B2", "fold-calib": "#56B4E9", "nm_silu-calib": "#CC79A7",
                   "bn_prune-calib": "#000000"}  # fmt: skip


def copy_fixtures(dst: Path, edit=None) -> Path:
    """Copy every fixture CSV to ``dst``. ``edit(name, header, rows)`` may change them."""
    dst.mkdir(parents=True, exist_ok=True)
    for src in sorted(FIXTURES.glob("*.csv")):
        with open(src, newline="") as fh:
            data = list(csv.reader(fh))
        header, rows = data[0], data[1:]
        if edit is not None:
            header, rows = edit(src.name, header, rows)
        with open(dst / src.name, "w", newline="") as fh:
            csv.writer(fh, lineterminator="\n").writerows([header, *rows])
    return dst


@pytest.fixture(scope="module")
def rendered(tmp_path_factory) -> dict:
    """Run every script once on the fixtures. Name -> (process, output folder)."""
    out = {}
    for name in FIGURES:
        folder = tmp_path_factory.mktemp(f"fig_{name}")
        out[name] = (run_script(name, FIXTURES, folder), folder)
    return out


@pytest.mark.parametrize("name", FIGURES)
def test_writes_one_pdf_of_the_right_width(rendered, name):
    proc, folder = rendered[name]
    assert proc.returncode == 0, proc.stderr
    pdfs = sorted(folder.glob("*.pdf"))
    assert [p.name for p in pdfs] == [f"fig_{name}.pdf"]
    sizes = page_sizes(pdfs[0])
    assert len(sizes) == 1, f"{len(sizes)} pages (a blank first page?)"
    assert sizes[0][0] == pytest.approx(FIGURES[name][0], abs=0.01)
    assert "Error" not in proc.stderr and "Warning" not in proc.stderr, proc.stderr


@pytest.mark.parametrize("name", FIGURES)
def test_only_liberation_serif_embedded(rendered, name):
    proc, folder = rendered[name]
    assert proc.returncode == 0, proc.stderr
    rows = fonts(folder / f"fig_{name}.pdf")
    assert rows, "no font in the PDF"
    for row in rows:
        base = row["name"].split("+", 1)[-1]
        assert base.startswith("LiberationSerif"), row
        assert row["emb"] == "yes", row


def test_scripts_report_what_they_leave_out(rendered):
    out = rendered["compression"][0].stdout
    assert "left out" in out and "fold-none" in out and "recovery_view=retain" in out
    assert "left out" in rendered["side_by_side"][0].stdout
    assert "fewer seeds" in rendered["order"][0].stdout


@pytest.mark.parametrize(
    ("name", "file", "column"),
    [(n, f, c) for n, (_, files) in FIGURES.items() for f in files
     for c in ("model", VALUE_COLUMN.get(f, "mean"))],
)  # fmt: skip
def test_missing_column_stops_with_a_clear_message(tmp_path, name, file, column):
    def drop(fname, header, rows):
        if fname != file:
            return header, rows
        i = header.index(column)
        return header[:i] + header[i + 1:], [r[:i] + r[i + 1:] for r in rows]

    results = copy_fixtures(tmp_path / "results", drop)
    proc = run_script(name, results, tmp_path / "out")
    assert proc.returncode != 0
    assert f"fig_{name}: {file} lacks the column(s) {column}" in proc.stderr, proc.stderr
    assert not list((tmp_path / "out").glob("*.pdf"))


@pytest.mark.parametrize("name", FIGURES)
def test_header_only_inputs_are_skipped(tmp_path, name):
    results = copy_fixtures(tmp_path / "results", lambda f, h, r: (h, []))
    proc = run_script(name, results, tmp_path / "out")
    assert proc.returncode == 0, proc.stderr
    assert f"fig_{name}: no data yet, skipped (" in proc.stdout
    assert not list((tmp_path / "out").glob("*.pdf"))


LINETYPE_CHECK = r"""
grDevices::pdf(NULL)  # never write Rplots.pdf into the repository
source("figures/theme_nmu.R")
source("figures/fig_compression.R")
b <- ggplot_build(build_compression())
cat("linetypes", sort(unique(as.character(b$data[[1]]$linetype))), "\n", sep = "\t")
sc <- b$plot$scales$get_scales("linetype")
cat("labels", sc$get_labels(), "\n", sep = "\t")
"""


def test_compression_draws_own_view_recovery(tmp_path):
    """Block B recovers on each model's own data: only ``own`` rows, both line types drawn."""
    def own_only(fname, header, rows):
        if fname != "curves_compression.csv":
            return header, rows
        i = header.index("recovery_view")
        return header, [r for r in rows if r[i] != "retain"]

    results = copy_fixtures(tmp_path / "results", own_only)
    script = tmp_path / "linetypes.R"
    script.write_text(LINETYPE_CHECK)
    env = figures_env(NMU_RESULTS_DIR=str(results), NMU_FIGURES_OUT=str(tmp_path / "out"))
    proc = run_figures_env("Rscript", str(script), env=env)
    assert proc.returncode == 0, proc.stderr
    seen = {}
    for line in proc.stdout.splitlines():
        parts = [p for p in line.split("\t") if p.strip()]
        if parts and parts[0] in ("linetypes", "labels"):
            seen[parts[0]] = parts[1:]
    assert seen["linetypes"] == ["22", "solid"], proc.stdout
    assert seen["labels"] == ["None", "Own data"], proc.stdout
    assert "recovery_view" not in proc.stdout


def test_compression_reports_retain_view_rows(rendered):
    """Rows with the retain view are not drawn and are named in the left-out report."""
    out = rendered["compression"][0].stdout
    line = next(x for x in out.splitlines() if "recovery view is not own" in x)
    assert "recovery_view=retain" in line and "recovery_view=own" not in line


def test_rows_without_usable_data_are_skipped(tmp_path):
    """Rows exist, but none for the figure (only rate 5%): skipped, not an error."""
    def rate5(fname, header, rows):
        if fname != "curves_forget_time.csv":
            return header, rows
        i = header.index("rate")
        return header, [r for r in rows if r[i] == "5"]

    results = copy_fixtures(tmp_path / "results", rate5)
    proc = run_script("side_by_side", results, tmp_path / "out")
    assert proc.returncode == 0, proc.stderr
    assert "fig_side_by_side: no data yet, skipped (" in proc.stdout


def test_relapse_draws_one_panel_when_the_other_is_empty(tmp_path):
    results = copy_fixtures(tmp_path / "results",
                            lambda f, h, r: (h, [] if f == "curves_relapse_g.csv" else r))
    proc = run_script("relapse", results, tmp_path / "out")
    assert proc.returncode == 0, proc.stderr
    assert "panel (b) has no data yet" in proc.stdout
    assert page_sizes(tmp_path / "out" / "fig_relapse.pdf")[0][0] == pytest.approx(7.16, abs=0.01)


# --- Colours: read the palette and every figure's scales in R, not from the PDF -------------

COLOUR_CHECK = r"""
grDevices::pdf(NULL)  # never write Rplots.pdf into the repository
source("figures/theme_nmu.R")
for (code in names(METHOD_COLOURS)) cat("theme", "method", code, METHOD_COLOURS[[code]], "\n", sep = "\t")
for (code in names(VARIANT_COLOURS)) cat("theme", "variant", code, VARIANT_COLOURS[[code]], "\n", sep = "\t")
for (fig in c("side_by_side", "compression", "order", "relapse", "mechanism")) {
  source(file.path("figures", paste0("fig_", fig, ".R")))
  built <- get(paste0("build_", fig))()
  plots <- if (is.function(built)) attr(built, "plots") else list(built)
  for (p in plots) {
    b <- ggplot_build(p)
    for (aes_name in c("colour", "fill")) {
      sc <- b$plot$scales$get_scales(aes_name)
      if (is.null(sc)) next
      kind <- if (identical(sc$name, "Method")) "method" else if (identical(sc$name, "Compression")) "variant" else NA
      if (is.na(kind)) next
      codes <- if (kind == "method") METHOD_LEVELS else VARIANT_LEVELS
      mapped <- sc$map(codes)
      for (i in seq_along(codes)) cat(fig, kind, codes[i], mapped[i], "\n", sep = "\t")
    }
  }
}
"""


def colour_map(results: Path, tmp: Path) -> dict:
    script = tmp / "colours.R"
    script.write_text(COLOUR_CHECK)
    env = figures_env(NMU_RESULTS_DIR=str(results), NMU_FIGURES_OUT=str(tmp / "out"))
    proc = run_figures_env("Rscript", str(script), env=env)
    assert proc.returncode == 0, proc.stderr
    seen: dict = {}
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split("\t") if p.strip()]
        if len(parts) == 4 and parts[1] in ("method", "variant"):
            fig, kind, code, colour = parts
            seen.setdefault((fig, kind), {})
            prev = seen[(fig, kind)].get(code)
            assert prev in (None, colour.upper()), f"{fig}: {code} has two colours"
            seen[(fig, kind)][code] = colour.upper()
    return seen


def test_same_method_same_colour_in_every_figure(tmp_path):
    seen = colour_map(FIXTURES, tmp_path)
    assert seen[("theme", "method")] == METHOD_COLOURS
    assert seen[("theme", "variant")] == VARIANT_COLOURS
    method_figs = {f for f, k in seen if k == "method" and f != "theme"}
    assert method_figs == {"side_by_side", "order", "relapse", "mechanism"}
    for fig in method_figs:
        assert seen[(fig, "method")] == METHOD_COLOURS, fig
    assert seen[("compression", "variant")] == VARIANT_COLOURS


def test_missing_method_does_not_shift_colours(tmp_path):
    """Without FT and NegGrad+ rows, SCRUB and SSD keep their colours (fixed scale limits)."""
    def drop_methods(fname, header, rows):
        if "method" not in header:
            return header, rows
        i = header.index("method")
        return header, [r for r in rows if r[i] not in ("ft", "neggrad_plus")]

    results = copy_fixtures(tmp_path / "results", drop_methods)
    seen = colour_map(results, tmp_path)
    for fig in ("side_by_side", "order", "relapse", "mechanism"):
        assert seen[(fig, "method")] == METHOD_COLOURS, fig


# --- Theme of every built plot: the team's figure rules ------------------------------------

THEME_CHECK = r"""
grDevices::pdf(NULL)  # never write Rplots.pdf into the repository
source("figures/theme_nmu.R")
out <- function(...) cat(paste(..., sep = "\t"), "\n", sep = "")
for (fig in c("side_by_side", "compression", "order", "relapse", "mechanism")) {
  source(file.path("figures", paste0("fig_", fig, ".R")))
  built <- get(paste0("build_", fig))()
  plots <- if (is.function(built)) attr(built, "plots") else list(built)
  for (i in seq_along(plots)) {
    p <- plots[[i]]
    id <- paste0(fig, "#", i)
    th <- ggplot2:::plot_theme(p)
    out(id, "x_title_face", calc_element("axis.title.x.bottom", th)$face)
    out(id, "y_title_face", calc_element("axis.title.y.left", th)$face)
    out(id, "legend_position", calc_element("legend.position", th))
    out(id, "legend_direction", calc_element("legend.direction", th))
    for (grid in c("panel.grid.major.x", "panel.grid.major.y")) {
      e <- calc_element(grid, th)
      out(id, grid, if (inherits(e, "element_line") && !is.null(e$linewidth) && e$linewidth > 0)
        e$colour else "blank")
    }
    out(id, "family", calc_element("text", th)$family)
    out(id, "base_size", calc_element("text", th)$size)
    title <- get_labs(p)$title
    out(id, "title", if (is.null(title)) "none" else title)
    for (l in p$layers) {
      if (inherits(l$geom, "GeomPoint") && is.null(l$aes_params$size) == FALSE &&
          l$aes_params$size >= 1) {
        out(id, "point_border", l$aes_params$colour, l$aes_params$stroke)
      }
      if (inherits(l$geom, "GeomText")) out(id, "text_family", l$aes_params$family)
    }
  }
}
"""


def test_theme_follows_the_figure_rules(tmp_path):
    """Italic axis titles, legend below, visible major grid, serif 8 pt, no title, bold borders."""
    script = tmp_path / "theme.R"
    script.write_text(THEME_CHECK)
    env = figures_env(NMU_RESULTS_DIR=str(FIXTURES), NMU_FIGURES_OUT=str(tmp_path / "out"))
    proc = run_figures_env("Rscript", str(script), env=env)
    assert proc.returncode == 0, proc.stderr
    rows: dict = {}
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 3 and "#" in parts[0]:
            rows.setdefault(parts[0], []).append(parts[1:])
    figs = {k.split("#")[0] for k in rows}
    assert figs == set(FIGURES)
    for plot, items in rows.items():
        seen = {k: v for k, *v in items}
        assert seen["x_title_face"] == ["italic"] and seen["y_title_face"] == ["italic"], plot
        assert seen["legend_position"] == ["bottom"], plot
        assert seen["legend_direction"] == ["horizontal"], plot
        for grid in ("panel.grid.major.x", "panel.grid.major.y"):
            assert seen[grid] != ["blank"], (plot, grid)
        assert seen["family"] == ["Liberation Serif"] and seen["base_size"] == ["8"], plot
        assert seen["title"] == ["none"], plot
        borders = [v for k, *v in items if k == "point_border"]
        assert borders, f"{plot}: no point layer"
        for colour, stroke in borders:
            assert colour == "black" and float(stroke) >= 0.6, (plot, colour, stroke)
        for k, *v in items:
            if k == "text_family":
                assert v == ["Liberation Serif"], plot


# --- The pixi task --------------------------------------------------------------------------


def test_task_runs_every_script(tmp_path):
    env = figures_env(NMU_RESULTS_DIR=str(FIXTURES), NMU_FIGURES_OUT=str(tmp_path))
    proc = run_figures_env("figures", env=env)
    assert proc.returncode == 0, proc.stderr
    assert sorted(p.name for p in tmp_path.glob("*.pdf")) == sorted(
        f"fig_{n}.pdf" for n in FIGURES)
    assert "figures: 5 script(s) finished" in proc.stdout


def test_task_succeeds_on_header_only_inputs(tmp_path):
    results = copy_fixtures(tmp_path / "results", lambda f, h, r: (h, []))
    env = figures_env(NMU_RESULTS_DIR=str(results), NMU_FIGURES_OUT=str(tmp_path / "out"))
    proc = run_figures_env("figures", env=env)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("no data yet, skipped") == len(FIGURES)


def test_fixture_headers_match_m09():
    """The fixtures use the exact M09 columns (the header of each file in results/)."""
    for src in FIXTURES.glob("*.csv"):
        real = ROOT / "results" / src.name
        assert real.is_file(), real
        assert src.read_text().splitlines()[0] == real.read_text().splitlines()[0], src.name
