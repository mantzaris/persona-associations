"""Fixed-layout atlas. Scientific matrices, selection and summaries are computed on the Ada."""

import csv
import html
import math
from collections import defaultdict
from contextlib import ExitStack
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from .common import *
from .material import CORE, SEEDS, DOMAINS, DOMAIN, canonical, valid_form
from .design import DIMS, topic_id, TOPICS
from .panels import samples
from .secondary import onsimplex, graphmetrics
from . import theory
from phase2.network import leading_union
from phase2.drawing import graph, coordinates, save, COLORS, INK, PLUS, MINUS

NET = OUT / "networks"
LABELS = ["longer horizon", "shared benefit", "exploratory choice"]


def fl(x):
    return format(float(x), ".10g")


def figure(name, fig):
    save(fig, FIG / name)


def draw(ax, names, xy, comm, size, values, mask, change=False, labels=None, scale=1.0):
    graph(
        ax,
        names,
        xy,
        comm,
        size,
        (values * scale).tolist(),
        mask.tolist(),
        difference=change,
        labels=labels,
    )


def title(ax, label):
    ax.set_title(label, loc="left", fontsize=12, color=INK, fontweight="bold", pad=4)


def writex(name, names, xy, groups, size, a, b, mask, role=None, complete=False, raw=None):
    NET.mkdir(parents=True, exist_ok=True)
    sel = mask.nonzero().tolist()
    nodes = len(names)
    suffix = ".gexf.gz" if complete and len(sel) > 3000 else ".gexf"
    dest = NET / (name + suffix)
    aa, bb = a.tolist(), b.tolist()
    ra, rb = (raw[0].tolist(), raw[1].tolist()) if raw is not None else (aa, bb)
    with ExitStack() as ioctx:
        if suffix.endswith("gz"):
            rawfile = ioctx.enter_context(dest.open("wb"))
            compressed = ioctx.enter_context(
                gzip.GzipFile(filename="", mode="wb", fileobj=rawfile, mtime=0)
            )
            out = ioctx.enter_context(io.TextIOWrapper(compressed, encoding="utf-8", newline="\n"))
        else:
            out = ioctx.enter_context(dest.open("w"))
        out.write(
            '<?xml version="1.0" encoding="utf-8"?>\n<gexf xmlns="http://www.gexf.net/1.2draft" xmlns:viz="http://www.gexf.net/1.2draft/viz" version="1.2"><graph mode="static" defaultedgetype="directed">\n'
        )
        for group, attrs in (
            (
                "node",
                (
                    ("x", "double"),
                    ("y", "double"),
                    ("incoming", "double"),
                    ("community", "integer"),
                    ("role", "string"),
                ),
            ),
            (
                "edge",
                (
                    ("A", "double"),
                    ("B", "double"),
                    ("B_minus_A", "double"),
                    ("absolute_A", "double"),
                    ("absolute_B", "double"),
                ),
            ),
        ):
            out.write(f'<attributes class="{group}">')
            for k, typ in attrs:
                out.write(f'<attribute id="{k}" title="{k}" type="{typ}"/>')
            out.write("</attributes>\n")
        out.write("<nodes>\n")

        def attr(k, val):
            return f'<attvalue for="{k}" value="{html.escape(str(val), quote=True)}"/>'

        for i, w in enumerate(names):
            xx, yy = xy[i]
            col = COLORS[groups[i] % len(COLORS)].lstrip("#")
            rgb = [int(col[j : j + 2], 16) for j in (0, 2, 4)]
            data = (
                ("x", fl(xx)),
                ("y", fl(yy)),
                ("incoming", fl(size[i])),
                ("community", groups[i]),
                ("role", role[i] if role else "cue and target"),
            )
            out.write(
                f'<node id="n{i}" label="{html.escape(w, quote=True)}"><attvalues>'
                + "".join(attr(k, t) for k, t in data)
                + f'</attvalues><viz:position x="{300 * xx:.5f}" y="{300 * yy:.5f}" z="0"/><viz:color r="{rgb[0]}" g="{rgb[1]}" b="{rgb[2]}"/><viz:size value="{4 + 2 * min(3, math.sqrt(max(0, size[i]))):.3f}"/></node>\n'
            )
        out.write("</nodes><edges>\n")
        for e, (i, j) in enumerate(sel):
            assert i != j
            vals = (
                ("A", aa[i][j]),
                ("B", bb[i][j]),
                ("B_minus_A", bb[i][j] - aa[i][j]),
                ("absolute_A", ra[i][j]),
                ("absolute_B", rb[i][j]),
            )
            out.write(
                f'<edge id="{e}" source="n{i}" target="n{j}" weight="{fl((aa[i][j] + bb[i][j]) / 2)}"><attvalues>'
                + "".join(attr(k, fl(t)) for k, t in vals)
                + "</attvalues></edge>\n"
            )
        out.write("</edges></graph></gexf>\n")
    if not complete:
        write_rows(
            NET / (name + "_edges.csv"),
            [
                dict(
                    source=names[i],
                    target=names[j],
                    A=aa[i][j],
                    B=bb[i][j],
                    B_minus_A=bb[i][j] - aa[i][j],
                    absolute_A=ra[i][j],
                    absolute_B=rb[i][j],
                )
                for i, j in sel
            ],
        )
    return dict(file=dest.name, nodes=nodes, edges=len(sel), native_preview=name == "P12_32_display")


def nested_graphs(v):
    a, b = [
        torch.stack(
            [load_arrays(OUT / "large" / f"qwen_{s}_{r}.npz")["logp"].double().exp() for r in range(2)]
        ).mean(0)
        for s in (-1, 1)
    ]
    full = (a + b) / 2
    words = v["nested"][: len(a)]
    summary = graphmetrics(full)
    group = summary["community"].tolist()
    xy = coordinates(words, onsimplex(full).tolist(), group)
    sizes = summary["strength"].tolist()
    ns = [32, 64, 128, 256, len(a)]
    checks = []
    for n in ns:
        names = words[:n]
        pa = a[:n, :n]
        pb = b[:n, :n]
        ca, cb = onsimplex(pa), onsimplex(pb)
        display = leading_union(ca, cb, 3 if n <= 64 else 2)
        checks.append(
            writex(
                f"P12_{n}_display", names, xy[:n], group[:n], sizes[:n], ca, cb, display, raw=(pa, pb)
            )
        )
        if n in (32, len(a)):
            complete = ~torch.eye(n, dtype=torch.bool, device=GPU)
            checks.append(
                writex(
                    f"P12_{n}_complete",
                    names,
                    xy[:n],
                    group[:n],
                    sizes[:n],
                    ca,
                    cb,
                    complete,
                    complete=True,
                    raw=(pa, pb),
                )
            )
        from phase2.drawing import spaced_labels

        fig = plt.figure(figsize=(16.3, 9.0))
        grid = fig.add_gridspec(
            3,
            2,
            width_ratios=(2.25, 1),
            left=0.025,
            right=0.96,
            bottom=0.12,
            top=0.92,
            hspace=0.72,
            wspace=0.27,
        )
        ax = fig.add_subplot(grid[:, 0])
        pooled = (ca + cb) / 2
        draw(ax, names, xy[:n], group[:n], sizes[:n], pooled, display, labels=set())
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ranks = summary["strength"][:n].argsort(descending=True).tolist()
        order = list(dict.fromkeys([names.index(w) for w in CORE if w in names] + ranks))
        labels = order[: n if n <= 64 else 66]
        spaced_labels(ax, [names[j] for j in labels], [xy[j] for j in labels], 8.0 if n <= 64 else 6.9)
        title(ax, f"{n} measured concepts")
        for k, cue in enumerate(("key", "steak", "nurse")):
            right = fig.add_subplot(grid[k, 1])
            row = names.index(cue)
            indices = pooled[row].topk(4).indices.tolist()
            for rank, j in enumerate(indices):
                a0, b0 = float(ca[row, j]), float(cb[row, j])
                right.plot([a0, b0], [rank, rank], color="#889ba3", lw=1.3)
                right.scatter(
                    a0,
                    rank,
                    facecolor="white",
                    edgecolor=MINUS,
                    s=50,
                    lw=1.45,
                    zorder=3,
                    label="Negative pole" if rank == 0 else None,
                )
                right.scatter(
                    b0,
                    rank,
                    c=PLUS,
                    marker="x",
                    s=33,
                    lw=1.5,
                    zorder=4,
                    label="Positive pole" if rank == 0 else None,
                )
            right.set_yticks(range(4), [names[j] for j in indices])
            right.invert_yaxis()
            right.set_xlim(-0.03, 1.03)
            right.grid(axis="x", alpha=0.17)
            right.spines[["top", "right", "left"]].set_visible(False)
            right.tick_params(labelsize=9)
            title(right, cue.capitalize())
            if k == 0:
                right.legend(fontsize=8, frameon=False, loc="lower right")
            if k == 2:
                right.set_xlabel("Conditional association share")
        fig.text(
            0.03,
            0.057,
            f"Qwen · P12 · horizon contrast across two wordings. {int(display.sum()):,} displayed / {n * (n - 1):,} directed, non-self links. Arrow width gives the pooled conditional share.",
            fontsize=11,
            color=INK,
        )
        fig.text(
            0.03,
            0.028,
            "Colors identify communities and incoming strength sets size in the common 320-node layout. The three neighborhoods show both poles on a shared probability scale.",
            fontsize=10,
            color=INK,
        )
        figure(f"nested_{n}", fig)
    return checks


def organic(v):
    nr = {}
    rows = []
    for m in ("qwen", "phi"):
        records = list(samples(m, "seed")) + list(samples(m, "expand"))
        freq = {}
        for r in records:
            w = canonical(r["text"])
            if r["stop"] and valid_form(w):
                cue = r["cue"]
                freq[cue, w] = freq.get((cue, w), 0) + 1
        total = {c: sum(x["cue"] == c for x in records) for c in {x["cue"] for x in records}}
        nr[m] = (freq, total)
        rows.extend(
            dict(model=m, source=c, target=w, count=n, elicited=total[c])
            for (c, w), n in sorted(freq.items())
        )
    dump_gz(NET / "organic_empirical_edges.csv.gz", rows)
    cues = [w for domain in DOMAINS.values() for w in domain.split()[:2]]
    names = list(
        dict.fromkeys(cues + [j for c in cues for m in ("qwen", "phi") for j in v["by_cue"][m][c][:3]])
    )
    xx = []
    for m in ("qwen", "phi"):
        f, total = nr[m]
        xx.append(
            tensor([[f.get((c, w), 0) / total[c] if c in cues else 0 for w in names] for c in names])
        )
    a, b = xx
    pooled = (a + b) / 2
    pos = coordinates(names, pooled.tolist(), [0] * len(names))
    edges = pooled > 0
    edges.fill_diagonal_(False)
    size = pooled.sum(0).tolist()
    groups = [0 if w in cues else 1 for w in names]
    role = ["elicited cue" if w in cues else "response only in this view" for w in names]
    check = writex("organic_discovery", names, pos, groups, size, a, b, edges, role=role)
    fig = plt.figure(figsize=(17, 9.2))
    grid = fig.add_gridspec(
        3,
        2,
        width_ratios=(2.1, 1),
        left=0.025,
        right=0.965,
        bottom=0.10,
        top=0.92,
        hspace=0.69,
        wspace=0.25,
    )
    ax = fig.add_subplot(grid[:, 0])
    draw(ax, names, pos, groups, size, pooled, edges, labels=set())
    ax.set_xlim(-1.10, 1.10)
    ax.set_ylim(-1.10, 1.10)
    from phase2.drawing import spaced_labels

    order = list(
        dict.fromkeys(
            [names.index(c) for c in cues] + pooled.sum(0).argsort(descending=True).tolist()[:68]
        )
    )
    spaced_labels(ax, [names[j] for j in order], [pos[j] for j in order], 6.2)
    title(ax, "Development responses across 18 domains")
    for k, c in enumerate(("nurse", "key", "piano")):
        panel = fig.add_subplot(grid[k, 1])
        ci = names.index(c)
        cols = pooled[ci].topk(5).indices.tolist()
        for j, ind in enumerate(cols):
            lo, hi = float(a[ci, ind]), float(b[ci, ind])
            panel.plot([lo, hi], [j, j], color="#a7b8bf", lw=1.3, zorder=1)
            panel.scatter(
                [lo, hi],
                [j, j],
                s=[39, 36],
                c=[COLORS[0], COLORS[1]],
                edgecolor="white",
                lw=0.5,
                zorder=2,
            )
        panel.set_yticks(range(5), [names[ind] for ind in cols])
        panel.invert_yaxis()
        panel.set_xlim(-0.025, 1.025)
        panel.spines[["top", "right", "left"]].set_visible(False)
        panel.grid(axis="x", alpha=0.17)
        panel.tick_params(labelsize=9)
        title(panel, c.capitalize())
        if k == 2:
            panel.set_xlabel("Fraction of elicited responses")
    fig.text(
        0.035,
        0.035,
        f"36 cues · {len(names)} named nodes · {int(edges.sum())} observed links. Blue nodes are elicited cues, rust nodes are responses. In the insets, blue is Qwen and rust is Phi.",
        fontsize=10,
        color=INK,
    )
    figure("organic_discovery", fig)
    return check


def square_rect(p, cues, words):
    out = torch.zeros(len(words), len(words), dtype=p.dtype, device=GPU)
    for j, c in enumerate(cues):
        out[words.index(c)] = p[j]
    return out


def rect_contexts(v):
    targets = v["targets"]
    bases = [load_arrays(OUT / "fits" / f"{m}.npz")["baseline_p"] for m in ("qwen", "phi", "nemo")]
    ix = list(
        dict.fromkeys(
            [targets.index(w) for w in CORE]
            + [j for base in bases for j in base.topk(2, 1).indices.flatten().tolist()]
        )
    )
    words = [targets[j] for j in ix]
    maps = [square_rect(x[:, ix], CORE, words) for x in bases]
    pooled = torch.stack(maps).mean(0)
    gr = graphmetrics(pooled)
    group = gr["community"].tolist()
    xy = coordinates(words, pooled.tolist(), group)
    sz = pooled.sum(0).tolist()

    def read_map(m, i, d, s):
        x = torch.stack(
            [
                load_arrays(OUT / "assay" / m / f"{topic_id(i)}_{d}_{s}_{r}_0_ordinary.npz")["logp"]
                .double()
                .exp()
                for r in range(2)
            ]
        ).mean(0)
        return square_rect(x[:, ix], CORE, words)

    def threshold(x, n=2):
        k = torch.zeros_like(x, dtype=torch.bool)
        k.scatter_(1, x.abs().topk(n, 1).indices, True)
        k &= x.abs() > 1e-12
        k.fill_diagonal_(False)
        return k

    def multi(name, items, titles, diff=False):
        mask = torch.stack([threshold(a) for a in items]).any(0)
        sf = 1 / max(float(torch.stack(items).abs().max()), 1e-6) if diff else 1
        if diff:
            fig, rows = plt.subplots(
                2, len(items), figsize=(15.5, 7.6), gridspec_kw={"height_ratios": [2.7, 1]}
            )
            fig.subplots_adjust(left=0.09, right=0.985, bottom=0.14, top=0.95, wspace=0.45, hspace=0.05)
            axes, bars = rows
            edge_rows = []
        else:
            fig, axes = plt.subplots(1, len(items), figsize=(6.6 * len(items), 6.9))
        labels = set(CORE) | {words[j] for j in pooled.sum(0).topk(9).indices.tolist()}
        for index, (ax, x, t) in enumerate(zip(axes, items, titles)):
            draw(ax, words, xy, group, sz, x, mask, change=diff, labels=labels, scale=sf)
            title(ax, t)
            if diff:
                eligible = x.abs().clone()
                eligible.fill_diagonal_(-1)
                pos = eligible.flatten().topk(4).indices.tolist()
                pairs = [divmod(n, len(words)) for n in pos]
                vals = [100 * float(x[i, j]) for i, j in pairs]
                bar = bars[index]
                bar.barh(range(4), vals, color=[PLUS if v >= 0 else MINUS for v in vals], height=0.54)
                bar.set_yticks(range(4), [words[i] + " → " + words[j] for i, j in pairs], fontsize=8.7)
                bar.invert_yaxis()
                lim = 104 / sf
                bar.set_xlim(-lim, lim)
                bar.axvline(0, color=INK, lw=0.7)
                bar.grid(axis="x", alpha=0.13)
                bar.spines[["top", "right", "left"]].set_visible(False)
                bar.set_xlabel("Change in probability (percentage points)", fontsize=9)
                edge_rows.extend(
                    dict(panel=t, source=words[i], target=words[j], change=float(x[i, j]))
                    for i, j in pairs
                )
        if diff:
            write_rows(NET / (name + "_largest_edges.csv"), edge_rows)
            caption = f"Positive minus negative pole · teal gain, rust loss · common arrow scaling ×{sf:.1f} · each bar panel names its four largest non-self changes"
        else:
            caption = "Arrows point from elicited cue to named response · width follows absolute response probability · positions, baseline incoming sizes and communities shared"
        fig.text(0.025, 0.029, caption, fontsize=10, color=INK)
        figure(name, fig)

    multi(
        "model_backbones",
        maps,
        ["Qwen · neutral development", "Phi · neutral development", "NeMo · neutral development"],
    )
    a, b = [read_map("qwen", 12, 0, s) for s in (-1, 1)]
    multi("within_topic", [a, b], ["P12 · prompt payoff", "P12 · lasting payoff"])
    multi(
        "between_topics",
        [b, read_map("qwen", 13, 0, 1)],
        ["P12 · lasting payoff", "P13 · lasting payoff"],
    )
    effects = [read_map("qwen", 12, d, 1) - read_map("qwen", 12, d, -1) for d in range(3)]
    multi("dynamic_differences", effects, LABELS, True)
    multi(
        "cross_model_changes",
        [read_map(m, 12, 0, 1) - read_map(m, 12, 0, -1) for m in ("qwen", "phi", "nemo")],
        ["Qwen", "Phi", "NeMo"],
        True,
    )
    roles = ["measured cue and target" if w in CORE else "target only" for w in words]
    levels = writex(
        "P12_rectangular",
        words,
        xy,
        group,
        sz,
        a,
        b,
        threshold(a) | threshold(b),
        role=roles,
    )
    ordered = writex(
        "P12_horizon_differential", words, xy, group, sz, a, b, threshold(b - a), role=roles
    )
    return [levels, ordered]


def run(opts, device):
    v = read(OUT / "vocabulary.json")
    if opts == ["organic"]:
        return organic(v)
    from .release_audit import run as audit_scores

    from .order_audit import summarize as summarize_order

    audit_scores()
    summarize_order()
    checks = nested_graphs(v)
    checks.append(organic(v))
    checks.extend(rect_contexts(v))
    put(NET / "expected_exports.json", checks)
    from .plates import run as plates

    plates()
