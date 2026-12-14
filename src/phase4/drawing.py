"""Publication vectors. All statistical quantities are supplied by CUDA analyses."""

import math
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".local/phase4/matplotlib")
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from .common import *
from .graphs import COLORS

TEAL = "#13766E"
CLAY = "#AF513C"
INK = "#213D4A"
SLATE = "#477196"
GREY = "#81908E"
PALE = "#D8E4E0"
MODEL_COL = {"qwen": TEAL, "phi": CLAY, "nemo": SLATE}
LABEL = {"qwen": "Qwen", "phi": "Phi", "nemo": "NeMo"}


def setup():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.edgecolor": "#ADB9B9",
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.grid": False,
            "legend.frameon": False,
            "svg.hashsalt": "phase4-path-481927",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def grid(n=3, height=3.9, width=13.2, rows=1):
    f, ax = plt.subplots(rows, n, figsize=(width, height), squeeze=False, layout="constrained")
    return f, ax


def save(f, name):
    FIG.mkdir(parents=True, exist_ok=True)
    f.savefig(FIG / (name + ".svg"), metadata={"Date": "2026-12-14", "Creator": "Persona Associations"})
    f.savefig(
        FIG / (name + ".pdf"),
        metadata={"CreationDate": None, "ModDate": None, "Creator": "Persona Associations"},
    )
    plt.close(f)


def clean(ax, axis="y"):
    ax.grid(True, axis=axis, color="#D9E2E0", lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def interval(ax, i, s, color=TEAL, scale=1, horizontal=False):
    if not s or s.get("mean") is None:
        return
    mu, lo, hi = [scale * s[k] for k in ("mean", "lo", "hi")]
    if horizontal:
        ax.plot([lo, hi], [i, i], lw=1.8, c=color, zorder=3)
        ax.scatter(mu, i, c=color, s=33, zorder=4)
    else:
        ax.plot([i, i], [lo, hi], lw=1.8, c=color, zorder=3)
        ax.scatter(i, mu, c=color, s=33, zorder=4)


def probability_graph(
    ax,
    names,
    xy,
    communities,
    size,
    values,
    mask,
    *,
    difference=False,
    label_count=18,
    scale=None,
    log_reference=None,
):
    ax.set(xlim=(-1.18, 1.18), ylim=(-1.20, 1.20), aspect="equal")
    ax.axis("off")
    arr = values.detach()
    pos = xy.tolist()
    groups = communities.tolist()
    strength = size.tolist()
    indices = mask.nonzero().tolist()
    scale = scale or (0.075 if difference else 1.0)
    for i, j in indices:
        val = float(arr[i, j])
        fraction = abs(val) / scale
        if log_reference is not None:
            fraction = math.log1p(abs(val) / log_reference) / math.log1p(scale / log_reference)
        mag = min(1, fraction)
        if mag <= 1e-7:
            continue
        tone = (
            TEAL if difference and val >= 0 else CLAY if difference else COLORS[groups[i] % len(COLORS)]
        )
        arrow = FancyArrowPatch(
            pos[i],
            pos[j],
            arrowstyle="-|>",
            connectionstyle="arc3,rad=.12",
            shrinkA=2.2,
            shrinkB=2.5,
            mutation_scale=(7 if log_reference is not None else 4.3) + 3 * math.sqrt(mag),
            linewidth=0.32 + 1.8 * math.sqrt(mag),
            color=tone,
            alpha=0.12 + 0.76 * math.sqrt(mag),
            zorder=1,
        )
        ax.add_patch(arrow)
    ax.scatter(
        *zip(*pos),
        c=[COLORS[g % len(COLORS)] for g in groups],
        s=[14 + 18 * math.sqrt(max(x, 0)) for x in strength],
        linewidths=0.72,
        edgecolors="white",
        zorder=2,
    )
    ordered = sorted(
        range(len(names)), key=lambda j: (names[j] not in CFG["extended"], -strength[j], names[j])
    )
    boxes = []
    for i in ordered:
        if len(boxes) >= label_count:
            break
        x, y = pos[i]
        word = names[i]
        w = 0.031 * len(word) + 0.025
        for dx, dy in ((0, 0.055), (0, -0.075), (0.04, 0.088), (-0.04, -0.103)):
            cen = x + dx
            line = y + dy
            box = (cen - w / 2, cen + w / 2, line - 0.027, line + 0.027)
            if any(a < box[1] and b > box[0] and c < box[3] and d > box[2] for a, b, c, d in boxes):
                continue
            boxes.append(box)
            ax.text(
                cen,
                line,
                word,
                ha="center",
                va="center",
                fontsize=7.4,
                zorder=4,
                color=INK,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.18),
            )
            break


def annotation(ax, text):
    ax.text(0.01, -0.20, text, transform=ax.transAxes, ha="left", va="top", fontsize=8, color="#536B74")
