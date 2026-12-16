"""Matplotlib charts in the live demo's visual style (demo_ui: palette, Plus Jakarta Sans / JetBrains Mono).

Every research script saves its figures through these helpers so the PNGs match the dashboards:
green = benign / primary series, orange = attack / secondary series, faint blueprint grid, hollow end markers.
Fonts are static TTF instances of the demo's bundled fonts (SIL OFL, see fonts/OFL-*.txt); if they cannot be
loaded the charts fall back to matplotlib's default sans-serif.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

GREEN = "#6ea72e"
GREEN_LIGHT = "#8cc444"
GREEN_50 = "#f2f8e9"
ORANGE = "#e5833a"
BLUE = "#3d7ea6"
PURPLE = "#8a5cc2"
INK = "#141813"
INK_2 = "#353b33"
MUTED = "#6b7268"
FAINT = "#a1a69d"
GRID = "#eceee9"
LINE = "#d9dcd4"
SERIES = [GREEN, ORANGE, BLUE, PURPLE, "#c49a00", "#2f8f83"]

SANS = "Plus Jakarta Sans"
MONO = "JetBrains Mono"
_FONT_DIR = Path(__file__).resolve().parent / "fonts"
_applied = False


def apply() -> None:
    """Register the demo fonts and set rcParams once per process."""
    global _applied
    if _applied:
        return
    _applied = True
    for ttf in sorted(_FONT_DIR.glob("*.ttf")):
        try:
            font_manager.fontManager.addfont(str(ttf))
        except Exception:  # a broken font file must never stop an experiment run
            pass
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [SANS, "Inter", "DejaVu Sans"],
        "font.monospace": [MONO, "DejaVu Sans Mono"],
        "font.size": 10,
        "figure.facecolor": "white",
        "figure.dpi": 100,
        "savefig.dpi": 160,
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": LINE,
        "axes.linewidth": 1.0,
        "axes.labelcolor": MUTED,
        "axes.labelsize": 9.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titlepad": 14,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        "grid.color": GRID,
        "grid.linestyle": (0, (2, 4)),
        "grid.linewidth": 1.0,
        "xtick.color": FAINT,
        "ytick.color": FAINT,
        "xtick.labelcolor": FAINT,
        "ytick.labelcolor": FAINT,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "legend.labelcolor": INK_2,
        "lines.linewidth": 2.2,
        "lines.solid_capstyle": "round",
        "patch.linewidth": 0,
    })


def _mono_ticks(ax) -> None:
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily("monospace")


def figure(figsize=(6.2, 4.4)):
    apply()
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


def titled(ax, title: str, subtitle: str | None = None) -> None:
    """Left-aligned bold title with an optional muted subtitle underneath (like the dashboard card heads)."""
    if subtitle:
        ax.set_title(title, pad=26)
        ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction", xytext=(0, 9), textcoords="offset points",
                    fontsize=8.5, color=FAINT, va="bottom", ha="left")
    else:
        ax.set_title(title)


def line(ax, x, y, color=GREEN, label=None, fill=True, marker_end=True, baseline=0.0):
    """A series drawn like the dashboard charts: solid line, soft area fill, hollow end marker."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ax.plot(x, y, color=color, label=label)
    if fill and len(x) > 1:
        ax.fill_between(x, y, baseline, color=color, alpha=0.07, linewidth=0)
    if marker_end and len(x):
        ax.plot(x[-1:], y[-1:], "o", color=color, markerfacecolor="white", markeredgewidth=2, markersize=6)


def save(fig, path) -> None:
    for ax in fig.axes:
        _mono_ticks(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


# ---------- Ready-made charts used by the scripts ----------

def roc_chart(fpr, tpr, path, title: str, auc: float | None = None) -> None:
    fig, ax = figure((5.2, 4.4))
    ax.plot([0, 1], [0, 1], color=FAINT, linestyle=(0, (4, 4)), linewidth=1.2)
    line(ax, fpr, tpr, GREEN, label=f"ROC-AUC {auc:.4f}" if auc is not None else None, marker_end=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    titled(ax, title, "ROC curve")
    if auc is not None:
        ax.legend(loc="lower right")
    save(fig, path)


def pr_chart(recall, precision, path, title: str, ap: float | None = None) -> None:
    fig, ax = figure((5.2, 4.4))
    line(ax, recall, precision, ORANGE, label=f"Average precision {ap:.4f}" if ap is not None else None,
         marker_end=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    titled(ax, title, "Precision-recall curve")
    if ap is not None:
        ax.legend(loc="lower left")
    save(fig, path)


_CM_MAP = LinearSegmentedColormap.from_list("demo_green", ["#ffffff", GREEN_50, GREEN_LIGHT, GREEN])


def confusion_chart(cm, path, title: str) -> None:
    """cm = [[tn, fp], [fn, tp]] (rows actual, columns predicted)."""
    cm = np.asarray(cm)
    fig, ax = figure((5.0, 4.4))
    ax.grid(False)
    total = cm.sum() or 1
    ax.imshow(cm / max(cm.max(), 1), cmap=_CM_MAP, vmin=0, vmax=1)
    names = [["True negative", "False positive"], ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            dark = cm[i, j] / max(cm.max(), 1) > 0.55
            color = "white" if dark else INK
            ax.text(j, i - 0.08, f"{int(cm[i, j]):,}", ha="center", va="center", fontsize=15,
                    fontweight="bold", color=color)
            ax.text(j, i + 0.2, f"{names[i][j]} · {cm[i, j] / total:.1%}", ha="center", va="center",
                    fontsize=8, color="white" if dark else MUTED)
    ax.set_xticks([0, 1], ["Benign", "Attack"])
    ax.set_yticks([0, 1], ["Benign", "Attack"])
    ax.tick_params(labelcolor=INK_2, labelsize=9.5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for s in ax.spines.values():
        s.set_visible(False)
    titled(ax, title, "Confusion matrix")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def score_histogram(benign, attack, path, title: str, threshold: float | None = None, bins: int = 60) -> None:
    """Reconstruction-error distributions, benign in green and attack in orange (as on the dashboard)."""
    benign = np.asarray(benign, dtype=float)
    attack = np.asarray(attack, dtype=float)
    both = np.concatenate([benign, attack]) if len(attack) else benign
    edges = np.histogram(both, bins=bins)[1] if len(both) else bins
    fig, ax = figure((6.4, 4.2))
    if len(benign):
        ax.hist(benign, bins=edges, density=True, color=GREEN_LIGHT, alpha=0.75, label=f"Benign · {len(benign):,}")
    if len(attack):
        ax.hist(attack, bins=edges, density=True, color=ORANGE, alpha=0.65, label=f"Attack · {len(attack):,}")
    if threshold is not None:
        ax.axvline(threshold, color=INK, linewidth=1.3, linestyle=(0, (4, 3)))
        ax.text(threshold, 1.0, f" threshold {threshold:.4g}", transform=ax.get_xaxis_transform(),
                fontsize=8, color=INK_2, va="top", fontfamily="monospace")
    ax.set_xlabel("Reconstruction error")
    ax.set_ylabel("Density")
    titled(ax, title, "Anomaly-score distribution")
    ax.legend(loc="upper right")
    save(fig, path)


def history_chart(train, val, path, title: str, ylabel: str = "MSE") -> None:
    fig, ax = figure((6.4, 4.2))
    epochs = np.arange(1, len(train) + 1)
    line(ax, epochs, train, GREEN, label="Training")
    if val is not None and len(val):
        line(ax, np.arange(1, len(val) + 1), val, ORANGE, label="Benign validation", fill=False)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    titled(ax, title, "Training history")
    ax.legend(loc="upper right")
    save(fig, path)
