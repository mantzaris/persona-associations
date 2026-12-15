"""Fixed-coordinate scientific plates from the measured networks and frozen predictions."""

import math
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from .graph import *
from .networks import COLORS
from .network_stats import block_mean
from phase3.common import read_rows

INK = "#233641"
TEAL = "#007A71"
RUST = "#BD552D"
PURPLE = "#875794"
GRAY = "#9AA9AC"
SUBJECT = {"qwen": "Qwen2.5-7B", "phi": "Phi-4-mini"}
MODEL_COL = {"qwen": TEAL, "phi": RUST}


def init():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.edgecolor": "#BCC8C9",
            "xtick.color": INK,
            "ytick.color": INK,
            "svg.hashsalt": "phase6-610247",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    FIG.mkdir(parents=True, exist_ok=True)


def save(f, name):
    f.savefig(
        FIG / (name + ".pdf"),
        metadata={"Creator": "Persona Associations", "CreationDate": None, "ModDate": None},
        bbox_inches="tight",
        pad_inches=0.08,
    )
    path = FIG / (name + ".svg")
    f.savefig(
        path,
        metadata={"Creator": "Persona Associations", "Date": "2026-12-14"},
        bbox_inches="tight",
        pad_inches=0.08,
    )
    path.write_text("\n".join(l.rstrip(" \t") for l in path.read_text().splitlines()) + "\n")
    plt.close(f)


def page(r, c, w, h):
    return plt.subplots(r, c, figsize=(w, h), squeeze=False, layout="constrained")


def story(ax, title):
    ax.set_title(title, loc="left", fontweight="bold", pad=7)


def graph(
    ax,
    data,
    words,
    a,
    mask,
    labels,
    edge_values=None,
    edge_colors=None,
    size=13,
    scale=1.0,
    community_view=False,
):
    xy = data["pos"].tolist()
    groups = data["display_groups"].tolist()
    ix = torch.where(mask)
    ii, jj = ix[0].tolist(), ix[1].tolist()
    intensity = (a[ix] if edge_values is None else edge_values[ix]).abs().clamp_min(0)
    relative = (intensity / max(scale, 1e-20)).clamp(0, 1).sqrt()
    if community_view:
        widths = (0.65 + 2.7 * relative).tolist()
    elif edge_values is None:
        widths = (0.28 + 2.1 * relative).tolist()
    else:
        widths = (0.45 + 1.85 * relative).tolist()
    for k, (s, t) in enumerate(zip(ii, jj)):
        color = edge_colors[k] if edge_colors is not None else "#526D78"
        alpha = (
            0.80
            if community_view or edge_colors is not None
            else min(0.77, 0.24 + 0.37 * widths[k])
        )
        ax.add_patch(
            FancyArrowPatch(
                xy[s],
                xy[t],
                arrowstyle="-|>",
                mutation_scale=(10.0 if community_view else 5.2) + widths[k],
                shrinkA=5.0 if community_view else 2.6,
                shrinkB=6.0 if community_view else 3.2,
                linewidth=widths[k],
                color=color,
                alpha=alpha,
                connectionstyle="arc3,rad=.055",
                zorder=1,
                rasterized=False,
            )
        )
    ax.scatter(
        [v[0] for v in xy],
        [v[1] for v in xy],
        s=size,
        c=[COLORS[v % len(COLORS)] for v in groups],
        edgecolors="white",
        linewidths=0.5,
        zorder=3,
    )
    for j in labels:
        ax.annotate(
            words[j],
            xy[j],
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.2,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.25),
            zorder=5,
        )
    ax.set(xlim=(-1.72, 1.72), ylim=(-1.20, 1.23), aspect="equal")
    ax.axis("off")


def label_ids(words):
    return [
        words.index(w)
        for w in (
            "banana",
            "key",
            "memory",
            "river",
            "piano",
            "chef",
            "moon",
            "clock",
            "balance",
            "tree",
            "door",
            "friend",
        )
    ]


def fingerprint(m, d, words, change_limit):
    f, axes = page(2, 2, 13, 8)
    labels = label_ids(words)
    for r in (0, 1):
        for a, arm in enumerate(("AB", "BA")):
            ax = axes[r, a]
            graph(ax, d, words, d["example"][r, a], d["display_mask"], labels)
            story(ax, f"Wording {r + 1} · {arm}")
    save(f, "fingerprint_" + m)
    f, ax = page(1, 2, 12, 4.65)
    delta = d["difference"]
    prod = d["contribution"]
    keep = no_self(delta.abs().mean(0)).flatten().topk(62).indices
    mask = torch.zeros_like(prod, dtype=torch.bool).flatten()
    mask[keep] = True
    mask = mask.reshape_as(prod)
    stable = d["display_mask"] & (delta.abs().amax(0) < 0.002)
    mask |= stable & (d["neutral"] > 0.10)
    ii, jj = torch.where(mask)
    d1, d2 = delta[:, ii, jj]
    pal = [
        TEAL if a > 0 and b > 0 else RUST if a < 0 and b < 0 else PURPLE
        for a, b in zip(d1.tolist(), d2.tolist())
    ]
    for i in range(len(pal)):
        if max(abs(float(d1[i])), abs(float(d2[i]))) < 0.002:
            pal[i] = GRAY
    graph(
        ax[0, 0],
        d,
        words,
        d["neutral"],
        mask,
        labels,
        delta.abs().mean(0),
        pal,
        size=23,
        scale=change_limit,
    )
    story(ax[0, 0], "Directed changes across the two wordings")
    a = ax[0, 1]
    sort = prod.abs().flatten().argsort(descending=True)[:9]
    indices = [divmod(z, len(words)) for z in sort.tolist()]
    y = list(range(len(indices)))
    v = (prod.flatten()[sort] * 1e6).tolist()
    a.barh(y, v, color=[TEAL if x >= 0 else PURPLE for x in v])
    a.set_yticks(y, [words[i] + " → " + words[j] for i, j in indices], fontsize=8)
    a.invert_yaxis()
    a.axvline(0, color=INK, lw=0.7)
    a.set_xlabel("Signed same-edge contribution × 10⁶")
    story(a, "Largest contributions by magnitude")
    f.legend(
        [Line2D([0], [0], color=k, lw=2) for k in (TEAL, RUST, PURPLE, GRAY)],
        ["strengthens twice", "weakens twice", "opposite signs", "stable strong edge"],
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    save(f, "signed_" + m)


def matrices(m, d, words, amp, vmax, block_limit):
    f, axes = page(1, 3, 12.5, 4.1)
    order = d["communities"].argsort(stable=True)
    dd = d["difference"]
    for j, (a, title) in enumerate(
        (
            (d["neutral"], "Neutral · absolute probability"),
            (dd[0], "Wording 1 · AB minus BA"),
            (dd[1], "Wording 2 · AB minus BA"),
        )
    ):
        ax = axes[0, j]
        mat = a[order][:, order].cpu().numpy()
        im = ax.imshow(
            mat,
            interpolation="nearest",
            cmap="viridis" if j == 0 else "RdBu_r",
            vmin=0 if j == 0 else -amp,
            vmax=1 if j == 0 else amp,
        )
        breaks = torch.where(d["communities"][order][1:] != d["communities"][order][:-1])[
            0
        ].tolist()
        for b in breaks:
            ax.axhline(b + 0.5, color="white", lw=0.4, alpha=0.7)
            ax.axvline(b + 0.5, color="white", lw=0.4, alpha=0.7)
        ax.set_ylabel("Cue node")
        ax.set_xlabel("Response node")
        story(ax, title)
        f.colorbar(im, ax=ax, shrink=0.70)
    save(f, "square_" + m)
    f, axes = page(1, 3, 12, 4.1)
    groups = d["communities"]
    k = int(groups.max()) + 1
    net = block_mean(d["neutral"], groups)
    angles = torch.arange(k, device=GPU, dtype=torch.double) * 2 * torch.pi / k
    cpos = torch.stack((angles.cos(), angles.sin()), 1) * 0.94
    cm = net.clone()
    cm.fill_diagonal_(0)
    mask = torch.zeros_like(cm, dtype=torch.bool).scatter_(1, cm.topk(2).indices, True)
    incoming = no_self(d["neutral"]).sum(0)
    leaders = [int(incoming.masked_fill(groups != i, -1).argmax()) for i in range(k)]
    graph(
        axes[0, 0],
        {"pos": cpos, "display_groups": torch.arange(k, device=GPU)},
        [f"C{i + 1} · {words[leader]}" for i, leader in enumerate(leaders)],
        cm,
        mask,
        list(range(k)),
        size=75,
        scale=block_limit,
        community_view=True,
    )
    story(axes[0, 0], "Neutral flow between communities")
    block = d["community_delta"]
    for r in (0, 1):
        ax = axes[0, r + 1]
        im = ax.imshow((100 * block[r]).cpu().numpy(), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(k), [i + 1 for i in range(k)])
        ax.set_yticks(range(k), [i + 1 for i in range(k)])
        ax.set(xlabel="Destination community", ylabel="Source community")
        story(ax, f"Wording {r + 1} · mean change (pp)")
        f.colorbar(im, ax=ax, shrink=0.72)
    save(f, "community_" + m)


def path_panel(ax, record, title, good):
    xy = [(0.10, 0.36), (0.53, 0.80), (0.90, 0.36)]
    names = [record["target"], record["source"], record["response"]]
    roles = ["withheld cue", "observed cue", "response word"]
    for (i, j), color in zip(((0, 1), (1, 2), (0, 2)), ("#567480", TEAL, RUST)):
        ax.add_patch(
            FancyArrowPatch(
                xy[i],
                xy[j],
                arrowstyle="-|>",
                mutation_scale=12,
                shrinkA=8 + 2 * len(names[i]),
                shrinkB=10 + 3 * len(names[j]),
                lw=1.8,
                color=color,
                zorder=1,
            )
        )
    for i, ((x, y), word, role, color) in enumerate(zip(xy, names, roles, (RUST, TEAL, "#607487"))):
        ax.text(
            x,
            y,
            word,
            ha="center",
            va="center",
            fontsize=10,
            weight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=.30", facecolor=color, edgecolor="none"),
            zorder=3,
        )
        ax.text(x, y + (0.115 if i == 1 else -0.13), role, ha="center", fontsize=8, color=INK)
    source_ab, source_ba = record["source_probabilities"]
    target_ab, target_ba = record["target_probabilities"]
    notes = [
        (
            0.18,
            0.78,
            f"fitted weight {record['weight']:.3f}\nneutral edge {100 * record['neutral_edge']:.2f}%",
        ),
        (
            0.85,
            0.78,
            f"observed Δ√p {record['source_change']:+.4f}\nAB {100 * source_ab:.2f}% · BA {100 * source_ba:.2f}%",
        ),
        (
            0.50,
            0.12,
            f"forecast {record['predicted']:+.5f} · measured {record['target_change']:+.5f}\nAB {100 * target_ab:.2f}% · BA {100 * target_ba:.2f}%",
        ),
    ]
    for x, y, note in notes:
        ax.text(
            x,
            y,
            note,
            ha="center",
            va="center",
            fontsize=8.7,
            linespacing=1.25,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.7),
            zorder=4,
        )
    ax.set(xlim=(-0.05, 1.05), ylim=(-0.04, 1.04))
    ax.axis("off")
    ax.set_title(title, loc="left", color=TEAL if good else RUST, fontweight="bold", pad=6)


def predict_case(m, c, xlim):
    f = plt.figure(figsize=(12.4, 5.9), layout="constrained")
    grid = f.add_gridspec(2, 2, width_ratios=(1.0, 1.02), hspace=0.14, wspace=0.11)
    for row, (kind, title) in enumerate(
        (("agreement", "Correct direction"), ("reversal", "Reversed direction"))
    ):
        record = c["displayed_paths"][kind]
        path_panel(
            f.add_subplot(grid[row, 0]),
            record,
            f"{title} · {record['target']} → {record['response']}",
            kind == "agreement",
        )
    a = f.add_subplot(grid[:, 1])
    rows = c["predictions"]
    y = [0, 1, 2, 3.6, 4.6, 5.6]
    a.axvline(0, color="#82979D", lw=0.8)
    a.axhline(2.8, color="#D6DEDF", lw=0.8)
    for height, edge in zip(y, rows):
        a.plot(
            [edge["predicted"], edge["actual"]], [height, height], color="#9DADAE", lw=1.1, zorder=1
        )
    a.scatter(
        [v["predicted"] for v in rows], y, color=TEAL, marker="s", s=37, label="predicted", zorder=2
    )
    a.scatter(
        [v["actual"] for v in rows], y, color=RUST, marker="o", s=38, label="measured", zorder=3
    )
    a.set_yticks(y, [v["cue"] + " → " + v["response"] for v in rows], fontsize=9)
    a.set(xlim=xlim, ylim=(6.15, -0.95))
    a.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.992), ncol=2, handletextpad=0.3
    )
    a.set_xlabel("Signed square-root probability change, AB − BA")
    story(a, f"{SUBJECT[m]} · six withheld edges in {c['family']}")
    save(f, "prediction_" + m)


def case_edges(model, case, changes):
    """Display the same six held edges in both writers' measured probability changes."""
    edges = case["predictions"]
    sources = list(dict.fromkeys(edge["cue"] for edge in edges))
    targets = list(dict.fromkeys(edge["response"] for edge in edges))

    def positions(words):
        return {
            word: 0.5 if len(words) == 1 else 0.88 - 0.74 * i / (len(words) - 1)
            for i, word in enumerate(words)
        }

    source_y, target_y = positions(sources), positions(targets)
    f, axes = plt.subplots(1, 2, figsize=(10.6, 3.45))
    f.subplots_adjust(left=0.02, right=0.985, bottom=0.15, top=0.80, wspace=0.12)
    f.suptitle(
        f"{SUBJECT[model]} · {case['family']} · measured order changes",
        x=0.02,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    for w, (ax, values) in enumerate(zip(axes, changes, strict=True), 1):
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        ax.set_title(f"Wording {w}", fontsize=10, pad=4, weight="bold")
        ax.text(0.19, 0.99, "Cue", ha="right", color=INK, fontsize=8)
        ax.text(0.79, 0.99, "Response", ha="left", color=INK, fontsize=8)
        for j, (edge, delta) in enumerate(zip(edges, values, strict=True), 1):
            small = abs(delta) < 0.01
            color = GRAY if small else (TEAL if delta > 0 else RUST)
            arrow = FancyArrowPatch(
                (0.22, source_y[edge["cue"]]),
                (0.76, target_y[edge["response"]]),
                arrowstyle="-|>",
                shrinkA=0,
                shrinkB=1,
                mutation_scale=11,
                color=color,
                lw=0.45 + 1.1 * math.sqrt(abs(delta)),
                linestyle=":" if small else "-",
                zorder=1,
            )
            arrow.set_gid(f"wording-{w}-edge-{j}")
            ax.add_patch(arrow)
        sides = (
            (sources, 0.19, source_y, "right", "cue"),
            (targets, 0.79, target_y, "left", "response"),
        )
        for words, x, ys, align, role in sides:
            for word in words:
                label = ax.text(x, ys[word], word, ha=align, va="center", fontsize=9, weight="bold")
                label.set_gid(f"wording-{w}-{role}-{word}")
    handles = [
        Line2D([], [], color=TEAL, lw=2, label="Higher in AB"),
        Line2D([], [], color=RUST, lw=2, label="Higher in BA"),
        Line2D([], [], color=GRAY, lw=1, ls=":", label="Under 0.01 pp"),
        Line2D([], [], color=INK, lw=1.55, label="Width at 1 pp"),
        Line2D([], [], color=INK, lw=0.45 + 1.1 * math.sqrt(10), label="10 pp"),
    ]
    f.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8)
    save(f, "case_edges_" + model + "_" + case["role"])


def ego(m, c, case_tag):
    names = list(dict.fromkeys(["banana", "key", "memory", "river", "piano", "chef", *c["ego"]]))
    for ix in range(0, len(names), 4):
        group = names[ix : ix + 4]
        f, axes = page(len(group), 1, 9.8, 1.42 * len(group) + 0.35)
        for ax, w in zip(axes[:, 0], group):
            records = c["ego"][w]
            x = range(len(records))
            for j, v in enumerate(records):
                p = v["p"]
                ax.plot([j - 0.21, j - 0.05], [100 * p[0], 100 * p[1]], color=TEAL, lw=2)
                ax.plot([j + 0.05, j + 0.21], [100 * p[2], 100 * p[3]], color=RUST, lw=2)
                for dx, val, col, mark in (
                    (-0.21, p[0], TEAL, "o"),
                    (-0.05, p[1], TEAL, "s"),
                    (0.05, p[2], RUST, "o"),
                    (0.21, p[3], RUST, "s"),
                ):
                    ax.scatter(j + dx, 100 * val, color=col, marker=mark, s=15)
            ax.set_xlim(-0.43, 3.44)
            ax.set_xticks(list(x), [v["response"] for v in records])
            ax.set_ylabel(w + " →\n%")
            ax.grid(axis="y", alpha=0.15)
        f.legend(
            [
                Line2D([0], [0], color=k, marker=m0, lw=0)
                for k, m0 in ((TEAL, "o"), (TEAL, "s"), (RUST, "o"), (RUST, "s"))
            ],
            ["wording 1 AB", "wording 1 BA", "wording 2 AB", "wording 2 BA"],
            loc="outside lower center",
            ncol=4,
            frameon=False,
        )
        save(f, f"ego_{m}_{case_tag}_{ix // 4 + 1}")


def external_responses(panels, words):
    outside = read(OUT / "instrument.json")["words"][len(words) :]
    neutral = torch.stack([d["external_neutral"] for d in panels.values()]).mean(0)
    destinations = neutral.sum(0).argsort(descending=True, stable=True)[:6]
    neighbors = neutral[:, destinations].T.argsort(descending=True, stable=True)[:, :2]
    ordered_sources = list(dict.fromkeys(neighbors.flatten().tolist()))
    f, axes = page(2, 2, 11.5, 8.0)
    ax_limit = 0.02
    for j, (m, d) in enumerate(panels.items()):
        ax, bar = axes[:, j]
        base = d["external_neutral"]
        history = d["external_example"]
        change = history[:, 0] - history[:, 1]
        for row_index, source in enumerate(ordered_sources):
            y = 1 - (row_index + 0.5) / len(ordered_sources)
            ax.scatter(0.22, y, s=30, color=INK)
            ax.text(0.195, y, words[source], ha="right", va="center")
        for row_index, target in enumerate(destinations.tolist()):
            y = 1 - (row_index + 0.5) / len(destinations)
            ax.scatter(0.78, y, s=36, marker="s", color=PURPLE, zorder=3)
            ax.text(0.80, y, outside[target], ha="left", va="center")
            for source in neighbors[row_index].tolist():
                source_y = 1 - (ordered_sources.index(source) + 0.5) / len(ordered_sources)
                avg_delta = float(change[:, source, target].mean())
                color = TEAL if avg_delta >= 0.0001 else RUST if avg_delta <= -0.0001 else GRAY
                ax.add_patch(
                    FancyArrowPatch(
                        (0.23, source_y),
                        (0.77, y),
                        arrowstyle="-|>",
                        mutation_scale=10,
                        linewidth=0.45 + 4 * math.sqrt(float(base[source, target])),
                        color=color,
                        alpha=0.84,
                        connectionstyle="arc3,rad=.04",
                    )
                )
        ax.set(xlim=(-0.05, 1.05), ylim=(0, 1))
        ax.axis("off")
        story(ax, SUBJECT[m] + " · cue to response-only word")
        y = list(range(len(destinations)))
        shift = (100 * change[:, :, destinations].mean(1)).tolist()
        for r, dye, mark in ((0, TEAL, "o"), (1, RUST, "s")):
            bar.scatter(shift[r], y, s=30, color=dye, marker=mark, label=f"Wording {r + 1}")
        for k in y:
            bar.plot([shift[0][k], shift[1][k]], [k, k], color=GRAY, linewidth=0.8, zorder=0)
        ax_limit = max(
            ax_limit, float((100 * change[:, :, destinations].mean(1)).abs().max()) * 1.10
        )
        bar.set_yticks(y, [outside[k] for k in destinations.tolist()])
        bar.invert_yaxis()
        bar.axvline(0, color=INK, lw=0.7)
        bar.set_xlabel("Mean AB − BA over all 64 cues (percentage points)")
        bar.legend(loc="best", frameon=False)
    for ax in axes[1]:
        ax.set_xlim(-ax_limit, ax_limit)
    save(f, "external_responses")


def object_guide(words):
    """Show how four different scientific objects arise from one development family."""
    n = len(words)
    p = load_arrays(OUT / "core/qwen/N000.npz")["p"][..., :n]
    neutral = load_arrays(OUT / "calibration/qwen.npz")["a"]
    query = words.index("key")
    chosen = neutral[query].argsort(stable=True, descending=True)[:3]
    rest = 1 - p.sum(-1)
    assert (rest >= 0).all()
    root_law = torch.cat((p, rest[..., None]), -1).sqrt()
    distance = ((root_law[:, None] - root_law[None]).square().sum(-1).mean(-1) / 2).sqrt()

    f, axes = page(2, 2, 9.5, 7.2)
    row = p[0, query]
    bar_values = (
        torch.cat(
            (
                row[chosen],
                (row.sum() - row[chosen].sum()).reshape(1),
                rest[0, query].reshape(1),
            )
        )
        * 100
    )
    names = [words[j] for j in chosen.tolist()] + ["Other named", "Outside square"]
    ax = axes[0, 0]
    ax.barh(names, bar_values.tolist(), color=[TEAL, TEAL, TEAL, "#728B94", GRAY])
    ax.invert_yaxis()
    for index, value in enumerate(bar_values.tolist()):
        inside = value > 87
        label = "<0.01%" if 0 < value < 0.005 else f"{value:.2f}%"
        ax.text(
            value - 1.5 if inside else value + 1.2,
            index,
            label,
            ha="right" if inside else "left",
            va="center",
            color="white" if inside else INK,
            fontsize=8.5,
        )
    ax.set_xlim(0, 100)
    ax.set_xlabel("Absolute probability after wording 1 AB (%)")
    story(ax, "One cue · the response profile for key")

    neighbor = neutral[query].clone()
    neighbor[query] = -1
    ids = [query, *neighbor.argsort(stable=True, descending=True)[:2].tolist()]
    selected = [words[j] for j in ids]
    condition = ["W1 AB", "W1 BA", "W2 AB", "W2 BA"]
    absolute = 100 * p[0][ids][:, ids]
    delta = 100 * (p[0] - p[1])[ids][:, ids]
    limit = float(delta.abs().max().clamp_min(1e-10))
    palette = matplotlib.colors.LinearSegmentedColormap.from_list(
        "association-change", [RUST, "#FFFFFF", TEAL]
    )
    panels = (
        (
            axes[0, 1],
            absolute,
            selected,
            "Several cues · the directed network",
            "Response concept · absolute probability (%)",
            "Cue concept",
            "Blues",
            0,
            float(absolute.max()),
            ".2f",
        ),
        (
            axes[1, 0],
            1000 * distance,
            condition,
            "Four histories · distance between conditions",
            "Conversation · Hellinger distance × 1,000",
            "Conversation",
            "Purples",
            0,
            float(1000 * distance.max()),
            ".2f",
        ),
        (
            axes[1, 1],
            delta,
            selected,
            "Two orders · change on each directed edge",
            "Response concept · AB − BA (percentage points)",
            "Cue concept",
            palette,
            -limit,
            limit,
            "+.3f",
        ),
    )
    for ax, matrix, labels, title, xname, yname, colors, low, high, fmt in panels:
        tile = ax.imshow(matrix.cpu().numpy(), cmap=colors, vmin=low, vmax=high, aspect="auto")
        for i, values in enumerate(matrix.tolist()):
            for j, value in enumerate(values):
                red, green, blue, _ = tile.cmap(tile.norm(value))
                ink = "white" if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.53 else INK
                label = format(value, fmt)
                if value and float(label) == 0:
                    label = format(value, "+.1e" if low < 0 else ".1e")
                ax.text(j, i, label, ha="center", va="center", color=ink, fontsize=10)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.tick_params(length=0)
        ax.set(xlabel=xname, ylabel=yname)
        story(ax, title)
    save(f, "four_network_objects")


def run(args, device):
    init()
    words = read(OUT / "instrument.json")["cues"]
    object_guide(words)
    if args == ["objects"]:
        return
    if args:
        raise ValueError(args)
    cases = read(OUT / "networks/cases.json")
    panels = {m: load_arrays(OUT / "networks" / (m + "_panels.npz")) for m in CFG["models"]}
    amp = max(0.005, max(float(v["difference"].abs().quantile(0.99)) for v in panels.values()))
    vmax = max(
        float(v["community_delta"].abs().max().clamp_min(1e-12)) * 100 for v in panels.values()
    )
    block_limit = max(
        float(no_self(block_mean(d["neutral"], d["communities"])).max()) for d in panels.values()
    )
    change_limit = max(float(no_self(d["difference"].abs().mean(0)).max()) for d in panels.values())
    values = tensor(
        [
            edge[key]
            for selections in cases.values()
            for edge in selections[0]["predictions"]
            for key in ("predicted", "actual")
        ]
    )
    low, high = torch.aminmax(values)
    pad = (high - low).clamp_min(1e-6) * 0.06
    prediction_range = (float(low - pad), float(high + pad))
    external_responses(panels, words)
    for m, d in panels.items():
        fingerprint(m, d, words, change_limit)
        matrices(m, d, words, amp, vmax, block_limit)
        predict_case(m, cases[m][0], prediction_range)
        for case in cases[m]:
            p = tensor([edge["p"] for edge in case["predictions"]])
            changes = (100 * (p[:, ::2] - p[:, 1::2])).T.tolist()
            case_edges(m, case, changes)
        for case in (cases[m][0], cases[m][2]):
            ego(m, case, case["role"])
