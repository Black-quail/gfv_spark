"""Draw pooled precision–recall curves, validation loss and reliability diagrams."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve


BLUE, ORANGE, GREY, BLACK = "#0072B2", "#C56E00", "#707070", "#202020"
PR_SERIES = [
    ("Primary/E3", "E3 ensemble", BLUE, "-"),
    ("Primary/XGB", "XGBoost", ORANGE, "--"),
    ("Primary/TCN", "TCN", GREY, "-."),
    ("AdditionalFits/Lag-only", "Lag-only logistic", BLACK, ":"),
]
CALIBRATION_SERIES = [
    ("Primary/E3", "E3 ensemble", BLUE, "-", "o"),
    ("Primary/XGB", "XGBoost", ORANGE, "--", "s"),
    ("Primary/TCN", "TCN", GREY, "-.", "^"),
    ("Primary/L2 GLM", "L2 logistic", BLACK, ":", "D"),
]
POPULATIONS = ("ALL", "n>=5")
PANEL_TITLES = ("a  All eligible forecasts", "b  ≥5 target-week reports")


def polish(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#E5E5E5", linewidth=.6)
    ax.set_axisbelow(True)


def population_rows(aligned, population):
    return aligned if population == "ALL" else aligned.loc[aligned.n_target >= 5]


def check_metric(value, stored, name):
    if not np.isclose(value, stored, atol=1e-12, rtol=0):
        raise ValueError(f"{name} differs from the saved pooled estimate.")


def read_pooled(path):
    rows = pd.read_csv(path).set_index(["series_id", "population"])
    if not rows.index.is_unique:
        raise ValueError(f"Duplicate model and population in {path.name}.")
    return rows


def pooled_pr(eval_dir, ci_path):
    aligned = pd.read_parquet(eval_dir / "aligned_predictions.parquet",
                              columns=["n_target", "y_true", "weight"] + [s[0] for s in PR_SERIES])
    pooled = read_pooled(eval_dir / "metrics_pooled.csv")
    intervals = read_pooled(ci_path)
    # Preserve each panel's width while adding 12 points between the recall axes.
    width = 9.2
    panel_width = (.98 - .08) * width / 2.1
    gap = 12 / 72
    fig, axes = plt.subplots(1, 2, figsize=(width + gap, 5.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08 * width / (width + gap), right=1 - .02 * width / (width + gap),
                        bottom=.34, top=.93, wspace=.1 + gap / panel_width)
    for ax, pop, title in zip(axes, POPULATIONS, PANEL_TITLES):
        rows = population_rows(aligned, pop)
        y, w = rows.y_true.to_numpy(), rows.weight.to_numpy()
        for sid, label, color, style in PR_SERIES:
            pred = rows[sid].to_numpy()
            precision, recall, _ = precision_recall_curve(y, pred, sample_weight=w)
            ap = average_precision_score(y, pred, sample_weight=w)
            bounds = intervals.loc[(sid, pop)]
            check_metric(ap, pooled.at[(sid, pop), "AP"], f"{label} AP")
            check_metric(ap, bounds.plugin, f"{label} interval point estimate")
            if not (0 <= bounds.ci_lo <= bounds.ci_hi <= 1):
                raise ValueError(f"Invalid pooled interval for {sid} in {pop}.")
            ax.step(recall, precision, where="post", color=color, ls=style, lw=1.5,
                    label=f"{label}  AP {ap:.3f} ({bounds.ci_lo:.3f}–{bounds.ci_hi:.3f})")
        prevalence = np.average(y, weights=w)
        ax.axhline(prevalence, color="#777777", ls=(0, (2, 3)), lw=.9,
                   label=f"Weighted prevalence {prevalence:.3f}")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Weighted recall")
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.set_title(title, loc="left", fontweight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.23), fontsize=8.5,
                  frameon=False, handlelength=2.8)
        polish(ax)
    axes[0].set_ylabel("Weighted precision")
    return fig


def inner_loss(eval_dir):
    epochs = pd.read_csv(eval_dir / "tcn_es_epochs.csv").sort_values("year")
    if epochs.year.tolist() != [2022, 2023, 2024]:
        raise ValueError("Expected one training trace for each year from 2022 to 2024.")
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.985, bottom=.18, top=.79, wspace=.14)
    maximum, duration = 0., None
    for ax, row in zip(axes, epochs.itertuples()):
        loss = np.asarray(json.loads(row.inner_loss_by_epoch), dtype=float)
        selected = int(row.E_star)
        if not loss.size or not np.isfinite(loss).all() or selected != int(np.argmin(loss)) + 1:
            raise ValueError(f"The selected epoch does not match the loss trace for {row.year}.")
        if duration is not None and duration != len(loss):
            raise ValueError("Inconsistent epoch counts across folds.")
        duration = len(loss)
        maximum = max(maximum, float(loss.max()))
        ax.plot(np.arange(1, duration + 1), loss, color=BLUE, lw=1.5)
        ax.axvline(selected, color=GREY, lw=.9, ls="--")
        ax.scatter([selected], [loss[selected - 1]], marker="D", color=BLACK, s=26, zorder=3)
        ax.scatter([duration], [loss[-1]], marker="o", facecolor="white", edgecolor=BLUE, s=30, zorder=3)
        ax.set_title(f"{int(row.year)}  ·  selected epoch {selected}", loc="left")
        ax.set(xlim=(.5, duration + .5), xlabel="Epoch")
        ax.set_xticks([1, 10, 20, 30, 40] if duration == 40 else np.unique(np.linspace(1, duration, 5, dtype=int)))
        polish(ax)
    axes[0].set_ylim(0, maximum * 1.06)
    axes[0].set_ylabel("Weighted validation BCE")
    fig.legend([Line2D([], [], marker="D", color=BLACK, ls="none"),
                Line2D([], [], marker="o", mfc="white", color=BLUE, ls="none")],
               ["Selected first minimum", f"Epoch {duration}"], loc="upper center",
               bbox_to_anchor=(.56, .995), ncol=2, frameon=False)
    return fig


def reliability(eval_dir):
    aligned = pd.read_parquet(eval_dir / "aligned_predictions.parquet",
                              columns=["n_target", "y_true", "weight"] + [s[0] for s in CALIBRATION_SERIES])
    pooled = read_pooled(eval_dir / "metrics_pooled.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.9), sharex=True, sharey=True)
    fig.subplots_adjust(bottom=.30, left=.09, right=.98, top=.91, wspace=.13)
    for ax, pop, title in zip(axes, POPULATIONS, PANEL_TITLES):
        rows = population_rows(aligned, pop)
        weights, events = rows.weight.to_numpy(), rows.y_true.to_numpy()
        ax.plot([0, 1], [0, 1], c="#aaa", lw=1, ls="--")
        for sid, label, color, style, marker in CALIBRATION_SERIES:
            prob = rows[sid].to_numpy()
            bins = np.digitize(prob, np.linspace(0, 1, 11)[1:-1])
            predicted, observed = [], []
            ece = 0.
            for index in range(10):
                mask = bins == index
                weight = weights[mask].sum()
                if weight <= 0:
                    continue
                x = np.average(prob[mask], weights=weights[mask])
                y = np.average(events[mask], weights=weights[mask])
                predicted.append(x)
                observed.append(y)
                ece += weight / weights.sum() * abs(x - y)
            check_metric(ece, pooled.at[(sid, pop), "ECE"], f"{label} ECE")
            ax.plot(predicted, observed, color=color, ls=style, marker=marker, ms=4, lw=1.1,
                    label=f"{label}  pooled ECE {ece:.3f}")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Weighted mean predicted probability")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), frameon=False, fontsize=8.5)
    axes[0].set_ylabel("Weighted observed event frequency")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="figure", required=True)
    for name in ("pr", "loss", "reliability"):
        p = sub.add_parser(name)
        p.add_argument("eval_dir", type=Path, help="Directory of saved evaluation outputs")
        p.add_argument("output", type=Path)
        if name == "pr":
            p.add_argument("--pooled-ci", type=Path, required=True, help="Pooled AP interval CSV")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.labelsize": 10, "pdf.fonttype": 42, "savefig.facecolor": "white"})
    if args.figure != "reliability":
        plt.rcParams.update({"axes.edgecolor": "#777777", "text.color": BLACK,
                             "axes.labelcolor": BLACK, "xtick.color": BLACK, "ytick.color": BLACK})
    if args.figure == "pr":
        fig = pooled_pr(args.eval_dir, args.pooled_ci)
    elif args.figure == "loss":
        fig = inner_loss(args.eval_dir)
    else:
        fig = reliability(args.eval_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, bbox_inches="tight",
                pad_inches=.1 if args.figure == "reliability" else .12)
    plt.close(fig)


if __name__ == "__main__":
    main()
