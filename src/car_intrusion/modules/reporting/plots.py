"""Figures for the README and the report."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from car_intrusion.core.config import BUDGETS, FIGURES_DIR

LABELS = {"timing": "Timing rule", "autoencoder": "Autoencoder", "combined": "Combined"}
GROUPS = {
    "injected": "Injected (fuzzing and fabrication)",
    "masquerade": "Masquerade",
    "accelerator": "Accelerator (nothing injected)",
}
_COLOURS = {"timing": "#257de0", "autoencoder": "#f47230", "combined": "#00b894"}
_MARKERS = {"timing": "o", "autoencoder": "s", "combined": "D"}
_INK, _MUTED, _GRID, _AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
_BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fe", "#84b9f3", "#257de0", "#0e3d7e"])


def attack_label(attack: str) -> str:
    return attack.replace("max_", "").replace("_", " ").capitalize()


def plot_tradeoff(summary: pd.DataFrame) -> None:
    """False alarms per hour against share of attack recordings caught."""
    figure, panels = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for axes, group in zip(panels, ("injected", "masquerade"), strict=True):
        rows = summary[summary["group"] == group]
        for method, label in LABELS.items():
            line = rows[rows["method"] == method].sort_values("budget")
            axes.plot(
                line["false_alarms_per_hour"],
                line["caught"] * 100,
                color=_COLOURS[method],
                marker=_MARKERS[method],
                markersize=6,
                markeredgecolor="white",
                linewidth=2,
                label=label,
            )
        chance = rows[rows["method"] == "timing"].sort_values("budget")
        axes.plot(
            chance["budget"],
            chance["chance"] * 100,
            color=_MUTED,
            linewidth=1.2,
            linestyle=":",
            label="Random alarms",
        )
        axes.set_xscale("symlog", linthresh=1)
        axes.set_xticks(
            [0, 1, 2, 5, 10, 20, 50, 100], ["0", "1", "2", "5", "10", "20", "50", "100"]
        )
        axes.set_xlim(-0.1, 130)
        axes.minorticks_off()
        axes.set_ylim(-3, 103)
        count = int(rows["recordings"].iloc[0])
        axes.set_title(f"{GROUPS[group]}, {count} recordings", fontsize=11, color=_INK, loc="left")
        axes.set_xlabel("False alarms per hour, measured on held-out normal driving")
        _style(axes)
    panels[0].set_ylabel("Attack recordings caught (%)")
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        frameon=False,
        ncols=4,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.07),
        labelcolor=_INK,
    )
    figure.tight_layout()
    _save(figure, "tradeoff.png")


def plot_heatmap(table: pd.DataFrame, budget: int = BUDGETS[1]) -> None:
    """Share caught for every attack type and method at one budget."""
    rows = table[table["budget"] == budget]
    order = rows[["group", "attack", "recordings"]].drop_duplicates()
    order["rank"] = order["group"].map(list(GROUPS).index)
    order = order.sort_values(["rank", "attack"])
    values = rows.pivot(index=["group", "attack"], columns="method", values="caught")
    values = values.loc[list(zip(order["group"], order["attack"], strict=True)), list(LABELS)]
    figure, axes = plt.subplots(figsize=(7.4, 6.2))
    axes.pcolormesh(
        values.to_numpy() * 100, cmap=_BLUES, vmin=0, vmax=100, edgecolors="white", linewidth=2
    )
    for (row, column), value in np.ndenumerate(values.to_numpy()):
        axes.text(
            column + 0.5,
            row + 0.5,
            f"{value * 100:.0f}%",
            ha="center",
            va="center",
            color="white" if value > 0.5 else _INK,
        )
    names = [
        f"{attack_label(r.attack)}{' (masquerade)' if r.group == 'masquerade' else ''}"
        f"  n={r.recordings}"
        for r in order.itertuples()
    ]
    rates = rows.drop_duplicates("method").set_index("method")["false_alarms_per_hour"]
    axes.set_yticks(np.arange(len(names)) + 0.5, names)
    axes.set_xticks(
        np.arange(len(LABELS)) + 0.5,
        [f"{label}\n{rates[m]:.1f} false alarms/h" for m, label in LABELS.items()],
    )
    for edge in np.flatnonzero(np.diff(order["rank"])) + 1:
        axes.axhline(edge, color=_INK, linewidth=1.2)
    axes.invert_yaxis()
    axes.xaxis.tick_top()
    axes.tick_params(length=0, labelcolor=_INK)
    axes.spines[:].set_visible(False)
    axes.set_title(
        f"Attack recordings caught, budget of {budget} false alarms per hour",
        loc="left",
        fontsize=11,
        color=_INK,
        pad=14,
    )
    _save(figure, "heatmap.png")


def _style(axes: plt.Axes) -> None:
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color(_AXIS)
    axes.grid(color=_GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors=_MUTED, length=0)
    axes.xaxis.label.set_color(_MUTED)
    axes.yaxis.label.set_color(_MUTED)


def _save(figure: plt.Figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES_DIR / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(figure)
