"""Render the main paired comparison figure from its saved aggregate values."""
from __future__ import annotations

import argparse
import math

import pandas as pd
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


BLUE, ORANGE, BLACK = "#0072B2", "#C56E00", "#202020"
PANELS = {
    "A": "a  Lag-only comparisons",
    "B": "b  Predictor-group ablations",
    "C": "c  Training-duration sensitivity",
}
POPULATIONS = (
    ("ALL", .12, BLUE, "o", BLUE),
    ("n>=5", -.12, ORANGE, "s", "white"),
)


PAIRS = {
    "A": [
        ("lag_only", "AdditionalFits/Lag-only", "Reference/Persistence (y_t)", "Lag-only − persistence"),
        ("lag_only", "AdditionalFits/Lag-only", "Reference/Climatology (ISO wk)", "Lag-only − climatology"),
        ("lag_only", "Primary/XGB", "AdditionalFits/Lag-only", "XGBoost − lag-only"),
        ("lag_only", "Primary/E3", "AdditionalFits/Lag-only", "E3 ensemble − lag-only"),
    ],
    "B": [
        ("predictor_group_ablation", "AdditionalFits/XGB/full", "AdditionalFits/XGB/rates_only", "XGBoost: full − rates only"),
        ("predictor_group_ablation", "AdditionalFits/XGB/full", "AdditionalFits/XGB/no_rates", "XGBoost: full − no rates"),
        ("predictor_group_ablation", "AdditionalFits/TCN/full", "AdditionalFits/TCN/rates_only", "TCN: full − rates only"),
        ("predictor_group_ablation", "AdditionalFits/TCN/full", "AdditionalFits/TCN/no_rates", "TCN: full − no rates"),
    ],
    "C": [
        ("training_duration_sensitivity", "AdditionalFits/TCN/early_stopping", "AdditionalFits/TCN/full",
         "TCN: selected duration − fixed duration"),
    ],
}


def render(pairs_path: Path, output: Path, fixed_epochs: int = 40) -> None:
    pairs = pd.read_csv(pairs_path)
    pairs = pairs[pairs.estimator == "fold_mean"].set_index(["group", "model", "reference", "population"])
    if not pairs.index.is_unique:
        raise ValueError("Duplicate fold-mean comparison.")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.edgecolor": "#777777",
        "text.color": BLACK,
        "axes.labelcolor": BLACK,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(
        3, 1, figsize=(8.5, 8.5), sharex=True,
        gridspec_kw={"height_ratios": [4.3, 4.3, 1.5]},
    )
    fig.subplots_adjust(left=.43, right=.98, bottom=.09, top=.92, hspace=.49)
    lows, highs = [], []
    for ax, (panel, title) in zip(axes, PANELS.items()):
        comparisons = PAIRS[panel]
        labels = [label.replace("fixed duration", f"{fixed_epochs} epochs") for _, _, _, label in comparisons]
        positions = range(len(labels) - 1, -1, -1)
        for population, offset, color, marker, face in POPULATIONS:
            for position, (group, model, reference, label) in zip(positions, comparisons):
                row = pairs.loc[(group, model, reference, population)]
                point, low, high = row.delta_plugin, row.ci_lo, row.ci_hi
                if not all(math.isfinite(x) for x in (point, low, high)) or low > high:
                    raise ValueError(f"Invalid interval for {label} in {population}.")
                center = (low + high) / 2
                ax.errorbar(center, position + offset, xerr=[(high - low) / 2], fmt="none",
                            color=color, capsize=3, elinewidth=1.3)
                ax.plot(point, position + offset, marker=marker, ms=5.5, color=color,
                        mfc=face, mec=color, mew=1.2, zorder=3)
                lows.append(min(low, point))
                highs.append(max(high, point))
        ax.set_yticks(positions, labels)
        ax.tick_params(axis="y", length=0, pad=9)
        ax.set_ylim(-.5, len(labels) - .5)
        ax.axvline(0, color=BLACK, lw=1, ls="--")
        ax.set_title(title, loc="left", fontweight="bold", pad=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#E5E5E5", linewidth=.6)
        ax.set_axisbelow(True)

    axes[-1].set_xlim(min(-.015, min(lows) - .01), max(.23, max(highs) + .012))
    axes[-1].set_xlabel("Difference in mean weighted AP (2022–2024)", labelpad=9)
    fig.legend(
        [Line2D([], [], color=BLUE, marker="o", ls="none", markersize=6),
         Line2D([], [], color=ORANGE, marker="s", markerfacecolor="white", ls="none", markersize=6)],
        ["ALL", "Target-week reports ≥5"], loc="upper right", bbox_to_anchor=(.985, .988),
        ncol=2, frameon=False, columnspacing=1.7,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="Fold-mean contrasts in eval/paired_delta.csv")
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixed-epochs", type=int, default=40, help="Fixed TCN training duration")
    args = parser.parse_args()
    render(args.pairs, args.output, args.fixed_epochs)
