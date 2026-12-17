"""One consistent chart style for every figure (validated categorical palette, recessive axes)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# sequential (one hue, light -> dark) for heatmaps
SEQ = "Blues"
# sentiment: diverging poles + neutral grey midpoint (never a hue in the middle)
SENTIMENT_COLORS = {"frustrated": "#b8322f", "negative": "#ec8a8a", "neutral": "#bdbdbd", "positive": "#257de0"}
SENTIMENT_ORDER = ["frustrated", "negative", "neutral", "positive"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "legend.frameon": False,
})


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def barh(ax, labels, values, color=SERIES[0], fmt="{:.0f}", xlabel=""):
    y = range(len(labels))
    ax.barh(list(y), values, color=color, height=0.65)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    vmax = max(values) if len(values) else 1
    for i, v in enumerate(values):
        ax.text(v + vmax * 0.01, i, fmt.format(v), va="center", fontsize=8, color=TEXT2)
