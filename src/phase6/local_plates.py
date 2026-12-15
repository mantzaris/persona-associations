"""Directed ego graphs, reference bridges and fixed-coordinate temporal network plates."""

from .diagrams import *
from .network_stats import roles


def percent_label(p):
    value = 100 * p
    return f"{value:.2f}" if value >= 0.1 else f"{value:.2g}"


def neighborhood(m, case):
    ego = case["ego"]
    names = list(ego)
    f, axes = page(2, 4, 14.2, 6.7)
    for ax, w in zip(axes.flat, names):
        ax.axis("off")
        ax.set(xlim=(-1.18, 1.18), ylim=(-1.05, 1.24), aspect="equal")
        pts = [(-0.62, 0.66), (0.68, 0.67), (-0.64, -0.52), (0.68, -0.53)]
        ax.scatter(0, 0, s=300, color=INK, zorder=3)
        ax.text(
            0,
            0,
            w,
            fontsize=9,
            weight="bold",
            color="white",
            ha="center",
            va="center",
            bbox=dict(facecolor=INK, edgecolor="none", pad=2),
            zorder=4,
        )
        for pt, r in zip(pts, ego[w]):
            dx, dy = pt
            p = r["p"]
            d1, d2 = r["delta"]
            color = TEAL if d1 > 0 and d2 > 0 else RUST if d1 < 0 and d2 < 0 else PURPLE
            label = r["response"]
            if label == w:
                ax.add_patch(
                    FancyArrowPatch(
                        (-0.09, 0.035),
                        (0.085, 0.035),
                        connectionstyle="arc3,rad=-3.3",
                        color=color,
                        lw=1.4,
                        arrowstyle="-|>",
                        mutation_scale=9,
                    )
                )
                label += " (self)"
                ax.plot([0, dx], [0.24, dy], c=GRAY, ls=":", lw=0.65)
            else:
                ax.add_patch(
                    FancyArrowPatch(
                        (0, 0),
                        pt,
                        shrinkA=14,
                        shrinkB=9,
                        arrowstyle="-|>",
                        mutation_scale=9,
                        color=color,
                        lw=0.7 + 2 * max(p) ** 0.5,
                    )
                )
            ax.text(
                dx,
                dy,
                label,
                ha="center",
                va="center",
                weight="bold",
                fontsize=8.5,
                color=INK,
                bbox=dict(facecolor="#F2F5F4", edgecolor="#CCD7D6", pad=2),
            )
            sign = 1 if dy > 0 else -1
            ax.text(
                dx,
                dy + sign * 0.20,
                f"{percent_label(p[0])} → {percent_label(p[1])}\n{percent_label(p[2])} → {percent_label(p[3])}",
                fontsize=7.1,
                ha="center",
                va="center",
                color=INK,
            )
    for ax in list(axes.flat)[len(names) :]:
        ax.axis("off")
    axes.flat[-1].text(
        0.10,
        0.78,
        "Reading each edge",
        transform=axes.flat[-1].transAxes,
        fontsize=12,
        weight="bold",
    )
    axes.flat[-1].text(
        0.10,
        0.62,
        "First line    wording 1\nSecond line    wording 2\nValues    AB → BA (%)",
        transform=axes.flat[-1].transAxes,
        va="top",
        fontsize=9,
        linespacing=1.55,
    )
    for j, (txt, col) in enumerate(
        (("Stronger in AB twice", TEAL), ("Weaker in AB twice", RUST), ("Opposite changes", PURPLE))
    ):
        axes.flat[-1].text(
            0.10,
            0.30 - 0.12 * j,
            txt,
            color=col,
            transform=axes.flat[-1].transAxes,
            fontsize=9,
            weight="bold",
        )
    save(f, "neighborhood_" + m)


def temporal_edges(m, ws, neutral):
    lookup = {}
    for lane in ("core", "lags"):
        base = OUT / lane / m / "N032"
        meta = read(base.with_suffix(".json"))["rows"]
        p = load_arrays(base.with_suffix(".npz"))["p"][..., : len(ws)]
        for r, v in zip(meta, p):
            lookup[(r["lag"], r["wording"], r["arm"])] = v
    # Choose the same 24 off-diagonal baseline links at every lag, two for each of twelve labeled cues.
    ii = label_ids(ws)
    mask = torch.zeros_like(neutral, dtype=torch.bool)
    dest = no_self(neutral)[ii].topk(2).indices
    mask[tensor(ii, torch.long)[:, None], dest] = True
    diff = torch.stack([lookup[(t, 0, "AB")] - lookup[(t, 0, "BA")] for t in CFG["lags"]])
    return mask, diff


def time_map(m, ws, data, mask, diff, volume):
    ls = CFG["lags"]
    f, axes = page(2, 4, 14, 6.35)
    xy = data["pos"].tolist()
    for j, t in enumerate(ls):
        ax = axes.flat[j]
        nodes = data["display_groups"].tolist()
        for u, v in zip(*[arr.tolist() for arr in torch.where(mask)]):
            val = float(diff[j, u, v])
            col = TEAL if val >= 0 else RUST
            width = 0.25 + 3.6 * (abs(val) / float(volume)) ** 0.5
            ax.add_patch(
                FancyArrowPatch(
                    xy[u],
                    xy[v],
                    arrowstyle="-|>",
                    mutation_scale=4 + width,
                    shrinkA=2,
                    shrinkB=2,
                    connectionstyle="arc3,rad=.045",
                    color=col,
                    lw=width,
                    alpha=0.8,
                )
            )
        ax.scatter(
            [r[0] for r in xy],
            [r[1] for r in xy],
            c=[COLORS[k] for k in nodes],
            s=10,
            edgecolors="white",
            linewidths=0.3,
        )
        for w in ("banana", "memory", "river", "piano"):
            point = xy[ws.index(w)]
            ax.annotate(
                w,
                point,
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=7.1,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.3),
            )
        ax.set(xlim=(-1.65, 1.65), ylim=(-1.15, 1.2), aspect="equal")
        ax.axis("off")
        story(ax, f"Lag {t}")
    f.legend(
        [Line2D([0], [0], color=c, lw=w) for c, w in ((TEAL, 2), (RUST, 2), (INK, 3.85))],
        [
            "AB larger than BA",
            "BA larger than AB",
            f"Maximum width = {100 * volume:.2f} percentage points",
        ],
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    save(f, "temporal_network_" + m)


def bridge_map(m, words, d):
    groups = d["communities"]
    rr = roles(d["neutral"], groups)
    choices = rr["participation"].argsort(descending=True)[:4]
    f, axes = page(1, 4, 13.2, 3.8)
    for ax, cue in zip(axes[0], choices.tolist()):
        a = d["neutral"].clone()
        a.fill_diagonal_(0)
        ix = a[cue].topk(4).indices.tolist()
        pos = [(-0.64, 0.55), (0.66, 0.55), (-0.65, -0.51), (0.65, -0.51)]
        ax.axis("off")
        ax.set(xlim=(-1.1, 1.1), ylim=(-0.92, 1.0), aspect="equal")
        ax.text(
            0,
            0,
            words[cue],
            ha="center",
            va="center",
            weight="bold",
            color="white",
            fontsize=10,
            bbox=dict(facecolor=COLORS[int(groups[cue])], edgecolor="none", pad=4),
            zorder=4,
        )
        for jj, (x, y) in zip(ix, pos):
            ax.add_patch(
                FancyArrowPatch(
                    (0, 0),
                    (x, y),
                    shrinkA=17,
                    shrinkB=13,
                    arrowstyle="-|>",
                    mutation_scale=10,
                    color="#6E8789",
                    lw=0.6 + 2 * float(a[cue, jj]) ** 0.5,
                )
            )
            ax.text(
                x,
                y,
                words[jj],
                ha="center",
                va="center",
                color=COLORS[int(groups[jj])],
                weight="bold",
            )
            ax.text(
                x,
                y + (0.17 if y > 0 else -0.17),
                f"P = {float(a[cue, jj]):.3g}",
                ha="center",
                fontsize=7.5,
            )
        story(ax, f"{words[cue]} · participation {float(rr['participation'][cue]):.2f}")
    save(f, "bridge_" + m)


def run(args, device):
    init()
    words = read(OUT / "instrument.json")["cues"]
    cases = read(OUT / "networks/cases.json")
    datasets = {m: load_arrays(OUT / "networks" / (m + "_panels.npz")) for m in CFG["models"]}
    edges = {m: temporal_edges(m, words, d["neutral"]) for m, d in datasets.items()}
    volume = max(float(diff[:, mask].abs().max().clamp_min(1e-12)) for mask, diff in edges.values())
    for m, d in datasets.items():
        neighborhood(m, cases[m][0])
        time_map(m, words, d, *edges[m], volume)
        bridge_map(m, words, d)
