"""Draw paired differences in fold-mean weighted AP for Figure 2 and Supplementary Figure 4."""
from __future__ import annotations

import argparse
from math import ceil, floor, isfinite
from pathlib import Path

import pandas as pd
from matplotlib import get_data_path
from matplotlib.ticker import MaxNLocator
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

POPULATIONS = ("ALL", "n>=5")
COLORS = ("#0072B2", "#C56E00")
INK, AXIS, GRID = "#202020", "#63686D", "#DFE3E5"
AXIS_TITLE = "Difference in fold-mean weighted AP (2022–2024)"
LAG = "AdditionalFits/Lag-only"
PRIMARY_CONTRASTS = (
    ("lag_only", LAG, "Reference/Persistence (y_t)"),
    ("lag_only", "Primary/XGB", LAG),
)
SYMPTOM_CONTRASTS = ("Lag-only minus Persistence", "XGBoost minus Lag-only")


def load_pairs(path, symptom=False):
    frame = pd.read_csv(path)
    if symptom:
        frame = frame.loc[frame.year == "fold_mean"].rename(
            columns={"delta_AP": "delta_plugin", "ci_low": "ci_lo", "ci_high": "ci_hi"})
        keys = ["comparison", "population"]
    else:
        frame = frame.loc[frame.estimator == "fold_mean"]
        keys = ["group", "model", "reference", "population"]
    indexed = frame.set_index(keys)
    if not indexed.index.is_unique:
        raise ValueError(f"Duplicate fold-mean comparison in {path.name}.")
    return indexed


def intervals(frame, key):
    values = []
    for population in POPULATIONS:
        row = frame.loc[(*key, population)]
        point, low, high = (float(row[name]) for name in ("delta_plugin", "ci_lo", "ci_hi"))
        if not all(map(isfinite, (point, low, high))) or low > high:
            raise ValueError(f"Invalid paired interval for {key} in {population}.")
        # The published plots use the same three-decimal precision as the tables.
        values.append(tuple(round(x, 3) for x in (point, low, high)))
    return values


def plot_range(rows, low, high, step):
    values = [value for row in rows for population in row for value in population]
    if min(values) < low or max(values) > high:
        ticks = MaxNLocator(nbins=5).tick_values(min(low, min(values)), max(high, max(values)))
        return ticks[0], ticks[-1], ticks
    ticks = [i * step for i in range(ceil(low / step), floor(high / step) + 1)]
    return low, high, ticks


def text(pdf, x, y, label, size, *, bold=False, center=False, color=INK):
    pdf.setFillColor(color)
    pdf.setFont("DejaVuSans-Bold" if bold else "DejaVuSans", size)
    (pdf.drawCentredString if center else pdf.drawString)(x, y, label)


def line(pdf, x1, y1, x2, y2, color, width):
    pdf.setStrokeColor(color)
    pdf.setLineWidth(width)
    pdf.line(x1, y1, x2, y2)


def marker(pdf, x, y, population):
    color = COLORS[population]
    pdf.setStrokeColor(color)
    pdf.setLineWidth(1.25)
    if population == 0:
        pdf.setFillColor(color)
        pdf.circle(x, y, 2.55, fill=1)
    else:
        pdf.setFillColor("white")
        pdf.rect(x - 2.65, y - 2.65, 5.3, 5.3, fill=1)


def new_plot(output, height):
    fonts = Path(get_data_path()) / "fonts/ttf"
    for name in ("DejaVuSans", "DejaVuSans-Bold"):
        pdfmetrics.registerFont(TTFont(name, str(fonts / f"{name}.ttf")))
    output.parent.mkdir(parents=True, exist_ok=True)
    pdf = Canvas(str(output), pagesize=(468, height), invariant=1)
    labels = ("All eligible forecasts", "≥5 target-week reports")
    widths = [pdfmetrics.stringWidth(s, "DejaVuSans", 8.7) for s in labels]
    span = sum(widths) + 2 * 9 + 2 * 2.65 + 28
    x = (468 - span) / 2 + 2.65
    for pop, (label, width) in enumerate(zip(labels, widths)):
        marker(pdf, x, height - 14.2, pop)
        text(pdf, x + 9, height - 17, label, 8.7)
        x += width + 9 + 29
    return pdf


def heading(pdf, x, y, letter, title):
    text(pdf, x, y, letter, 11, bold=True)
    text(pdf, x + 15, y, title, 10, bold=True)


def axis(pdf, bounds, left, right, bottom, top, labels=True):
    low, high, ticks = bounds

    def coord(value):
        return left + (value - low) * (right - left) / (high - low)

    for tick in ticks:
        x = coord(tick)
        if abs(tick) > 1e-10:
            line(pdf, x, bottom, x, top, GRID, .45)
        line(pdf, x, bottom, x, bottom - 3, AXIS, .6)
        if labels:
            text(pdf, x, bottom - 13, f"{tick:.2f}", 8, center=True)
    pdf.saveState()
    pdf.setDash(3, 2)
    line(pdf, coord(0), bottom, coord(0), top, AXIS, .9)
    pdf.restoreState()
    line(pdf, left, bottom, right, bottom, AXIS, .65)
    return coord


def draw_intervals(pdf, coord, values, y, separation):
    for pop, (point, low, high) in enumerate(values):
        cy = y + (separation if pop == 0 else -separation)
        line(pdf, coord(low), cy, coord(high), cy, COLORS[pop], 1.4)
        for end in (low, high):
            line(pdf, coord(end), cy - 2.7, coord(end), cy + 2.7, COLORS[pop], 1.15)
        marker(pdf, coord(point), cy, pop)


def render_main(primary, symptom, output):
    panels = [(intervals(primary, key), intervals(symptom, (alternate,)))
              for key, alternate in zip(PRIMARY_CONTRASTS, SYMPTOM_CONTRASTS)]
    bounds = plot_range([row for panel in panels for row in panel], -.02, .22, .05)
    pdf = new_plot(output, 168)
    heading(pdf, 94, 126, "a", "Lag-only − persistence")
    heading(pdf, 283, 126, "b", "XGBoost − lag-only")
    text(pdf, 9, 113, "Event definition", 7.7, color="#53595E")
    text(pdf, 9, 94, "Primary", 8.8)
    text(pdf, 9, 63, "≥1 symptom-positive", 8.4)
    text(pdf, 9, 52, "report", 8.4)
    for panel, left in zip(panels, (94, 283)):
        coord = axis(pdf, bounds, left, left + 173, 35, 113)
        for values, y in zip(panel, (97, 60)):
            draw_intervals(pdf, coord, values, y, 4.6)
    text(pdf, 275, 4, AXIS_TITLE, 9, center=True)
    pdf.save()


def render_sensitivity(primary, output, fixed_epochs):
    if fixed_epochs < 1:
        raise ValueError("Fixed training duration must be positive.")
    ablation = [intervals(primary, ("predictor_group_ablation", f"AdditionalFits/{model}/full",
                                    f"AdditionalFits/{model}/{view}"))
                for model in ("XGB", "TCN") for view in ("rates_only", "no_rates")]
    duration = intervals(primary, ("training_duration_sensitivity",
                                   "AdditionalFits/TCN/early_stopping", "AdditionalFits/TCN/full"))
    bounds = plot_range([*ablation, duration], -.004, .12, .02)
    pdf = new_plot(output, 278)
    heading(pdf, 10, 236, "a", "Predictor-group ablation")
    coord = axis(pdf, bounds, 189, 451, 105, 220, labels=False)
    for values, model, label, y in zip(ablation, ("XGBoost", "", "TCN", ""),
                                      ("Full − two rates only", "Full − rates excluded") * 2,
                                      (206, 181, 148, 123)):
        if model:
            text(pdf, 10, y - 3, model, 8.8, bold=True)
        text(pdf, 69, y - 3, label, 8.8)
        draw_intervals(pdf, coord, values, y, 4.2)
    heading(pdf, 10, 70, "b", "TCN training duration")
    coord = axis(pdf, bounds, 189, 451, 34, 67)
    text(pdf, 10, 46, "TCN", 8.8, bold=True)
    text(pdf, 51, 46, f"Selected duration − {fixed_epochs} epochs", 8.2)
    draw_intervals(pdf, coord, duration, 50, 4.2)
    text(pdf, 320, 4, AXIS_TITLE, 9, center=True)
    pdf.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="Primary eval/paired_delta.csv")
    parser.add_argument("output", type=Path, help="Output PDF")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--symptom-pairs", type=Path,
                      help="Figure 2: paired_AP_differences.csv from the symptom-positive refit")
    mode.add_argument("--sensitivity", action="store_true",
                      help="Supplementary Figure 4: predictor ablations and training duration")
    parser.add_argument("--fixed-epochs", type=int, default=40,
                        help="Fixed schedule for the sensitivity analysis (default: 40)")
    args = parser.parse_args()
    primary = load_pairs(args.pairs)
    if args.sensitivity:
        render_sensitivity(primary, args.output, args.fixed_epochs)
    else:
        render_main(primary, load_pairs(args.symptom_pairs, symptom=True), args.output)


if __name__ == "__main__":
    main()
