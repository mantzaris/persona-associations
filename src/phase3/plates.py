"""Vector figures from held-out compact measurements. CPU work is graphical layout and rendering."""

import math
import gzip
import csv
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from .common import *
from .design import DIMS
from .material import CORE, OLD
from .atlas import figure, title, draw, square_rect
from .secondary import graphmetrics, onsimplex
from .theory import closure
from phase2.drawing import INK, PLUS, MINUS, COLORS, coordinates

MODELS = ("qwen", "phi", "nemo")
DISPLAY = {"qwen": "Qwen", "phi": "Phi", "nemo": "NeMo"}
PALETTE = ["#246c87", "#bc6243", "#5f8457"]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9, color="#7c8a91")
    ax.grid(axis="y", alpha=0.16)
    ax.set_axisbelow(True)


def whisk(ax, x, val, col, label=None):
    mu, lo, hi = (val[k] for k in ("mean", "lo", "hi"))
    if mu is None:
        return
    err = [[max(0, mu - lo)], [max(0, hi - mu)]] if lo is not None else None
    ax.errorbar(x, mu, yerr=err, fmt="o", color=col, markersize=5, capsize=3, label=label)


def coverage(main, extra):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharey=True, layout="constrained")
    for ix, m in enumerate(MODELS):
        ax = axes[ix]
        data = extra["discovery"][m]["validation"]
        for j, k in enumerate(("old", "scored", "union", "own")):
            color = ["#9a9a9a", "#b46443", PLUS, "#3c628f"][j]
            for i, t in enumerate(("0", "0.7", "1.0")):
                row = data[t if t in data else "1"][k]
                whisk(
                    ax,
                    i + (j - 1.5) * 0.09,
                    row,
                    color,
                    ["Original 32", "Scored 120", "Two-model union", "Model-specific"][j]
                    if i == 0
                    else None,
                )
        title(ax, DISPLAY[m])
        ax.set_xticks([0, 1, 2], ["Greedy", "T = 0.7", "T = 1"])
        ax.set_ylim(-0.03, 1.04)
        style(ax)
    axes[0].set_ylabel("Fraction of unrestricted responses")
    axes[-1].legend(fontsize=8, loc="center right")
    figure("validation_coverage", fig)
    fig, ax = plt.subplots(figsize=(10, 6.6), layout="constrained")
    dom = list(extra["discovery"]["qwen"]["domains"]["0"])
    mat = tensor(
        [
            [extra["discovery"][m]["domains"][t][d]["mean"] for m in MODELS for t in ("0", "0.7", "1.0")]
            for d in dom
        ]
    )
    im = ax.imshow(mat.tolist(), aspect="auto", vmin=0, vmax=1, cmap="YlGnBu")
    ax.set_xticks(
        range(9), [f"{DISPLAY[m]}\n{t}" for m in MODELS for t in ("greedy", "T = 0.7", "T = 1")]
    )
    ax.set_yticks(range(len(dom)), dom)
    for i, row in enumerate(mat.tolist()):
        for j, vv in enumerate(row):
            ax.text(
                j,
                i,
                f"{100 * vv:.0f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if vv > 0.7 else INK,
            )
    for j in (2.5, 5.5):
        ax.axvline(j, color="white", lw=2.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.03)
    cb.set_label("Response coverage")
    title(ax, "Coverage by cue domain")
    figure("domain_coverage", fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    rows = read_rows(OUT / "nested_networks.csv")
    for j, k in enumerate(("mass", "nested_leader_retention")):
        ax = axes[j]
        for i, m in enumerate(MODELS[:2]):
            for sign, ls in (("-1", "-"), ("1", "--")):
                ss = [
                    r
                    for r in rows
                    if r["model"] == m and r["rewrite"] == "0" and r["sign"] == sign and r.get(k)
                ]
                ax.plot(
                    [int(r["size"]) for r in ss],
                    [float(r[k]) for r in ss],
                    ls + "o",
                    color=PALETTE[i],
                    label=f"{DISPLAY[m]} · {'positive' if sign == '1' else 'negative'}",
                    ms=4,
                )
        ax.set_xscale("log", base=2)
        ax.set_xticks([32, 64, 128, 256, 320], ["32", "64", "128", "256", "320"])
        ax.set_xlabel("Nested scored vocabulary")
        style(ax)
    axes[0].set_ylabel("Mean absolute mass")
    axes[1].set_ylabel("Old-node leader retained")
    axes[0].legend(fontsize=7)
    title(axes[0], "Probability captured")
    title(axes[1], "Effect of the next expansion")
    figure("vocabulary_diagnostics", fig)


def frontier_growth(extra):
    data = extra["frontier"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 4.5), layout="constrained")
    for m, col in zip(MODELS[:2], PALETTE, strict=False):
        rows = data["growth"][m]["waves"]
        ax.plot(
            [r["wave"] for r in rows],
            [r["novel_draw_fraction"] for r in rows],
            "o-",
            color=col,
            lw=2,
            label=DISPLAY[m],
        )
    ax.axhline(data["stopping_fraction"], color="#596b72", ls=":", label="Stopping threshold")
    title(ax, "How many draws introduced a new word?")
    ax.set_xlabel("Additional wave of up to 24 cues")
    ax.set_ylabel("Fraction outside the previous model dictionary")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8)
    for m, col in zip(MODELS, PALETTE):
        rows = data["independent_validation"][m]
        bx.plot(
            [r["additional_waves"] for r in rows],
            [r["coverage"]["1.0"]["mean"] for r in rows],
            "o-",
            color=col,
            lw=2,
            label=DISPLAY[m],
        )
    title(bx, "How much transferred to the fourth prompt?")
    bx.set_xlabel("Additional waves in the two-model union")
    bx.set_ylabel("Fraction covered at temperature 1")
    bx.set_ylim(0.5, 1.0)
    bx.legend(fontsize=8)
    for panel in (ax, bx):
        style(panel)
    figure("frontier_growth", fig)


def full_dictionary_neighbors():
    v = read(OUT / "vocabulary.json")
    source = OUT / "dictionary_mass/qwen/validation1"
    meta = read(source.with_suffix(".json"))
    p = load_arrays(source.with_suffix(".npz"))["logp"].double().exp()
    index = {name: i for i, name in enumerate(meta["terms"])}
    fig, axes = plt.subplots(3, 2, figsize=(12.2, 7.1), sharex=True, layout="constrained")
    examples = []
    assert set(index) == set(OLD) | set(v["union"])
    for i, cue in enumerate(("nurse", "key", "piano")):
        joined = p[meta["cues"].index(cue)]
        joined_leader = int(joined.argmax())
        for j, (name, support) in enumerate((("Original 32", OLD), ("Organic 1,614", v["union"]))):
            ax = axes[i, j]
            row = p[meta["cues"].index(cue), [index[w] for w in support]]
            mass = row.sum()
            leading = row.topk(3).indices.tolist()
            for y, k in enumerate(leading):
                absolute = float(row[k])
                conditional = float(row[k] / mass)
                examples.append(
                    dict(
                        model="qwen",
                        context="validation1",
                        cue=cue,
                        menu=name,
                        combined_menu_words=len(index),
                        combined_menu_mass=float(joined.sum()),
                        combined_menu_leader=meta["terms"][joined_leader],
                        combined_menu_leader_probability=float(joined[joined_leader]),
                        rank=y + 1,
                        word=support[k],
                        probability=absolute,
                        captured_mass=float(mass),
                        conditional_share=conditional,
                    )
                )
                ax.barh(
                    y,
                    conditional,
                    height=0.43,
                    color="#bad3d5",
                    edgecolor="none",
                    label="Share of this menu" if y == 0 else None,
                )
                ax.scatter(
                    absolute,
                    y,
                    color="#1c5169",
                    s=34,
                    zorder=3,
                    label="Absolute probability" if y == 0 else None,
                )
            ax.set_yticks(range(3), [support[k] for k in leading])
            ax.invert_yaxis()
            ax.set_xlim(-0.01, 1.015)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.grid(axis="x", alpha=0.15)
            mass_label = f"{float(mass):.2e}" if mass < 0.001 else f"{float(mass):.3f}"
            title(ax, f"{cue.capitalize()} · {name} · mass {mass_label}")
            if i == 2:
                ax.set_xlabel("Probability or conditional share")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False
    )
    write_rows(OUT / "networks/validation1_dictionary_neighbors.csv", examples)
    figure("full_dictionary_neighbors", fig)


def vocabulary_pair():
    v = read(OUT / "vocabulary.json")
    targets = v["targets"]
    cues = ["chef", "nurse", "key", "piano", "memory", "dream"]
    p = (
        load_arrays(OUT / "assay/qwen/P12_0_1_0_0_ordinary.npz")["logp"]
        .double()
        .exp()[[CORE.index(c) for c in cues]]
    )
    panels = [[targets.index(w) for w in OLD], [j for j, w in enumerate(targets) if w in v["union"]]]
    scores = []
    keep_names = list(cues)
    for ix in panels:
        reduced = closure(p[:, ix])
        full = torch.zeros_like(p)
        full[:, ix] = reduced
        scores.append(full)
        keep_names.extend(targets[j] for j in full.topk(2, 1).indices.flatten().tolist())
    words = list(dict.fromkeys(keep_names))
    chosen = [targets.index(w) for w in words]
    matrices = [square_rect(w[:, chosen], cues, words) for w in scores]
    pool = (matrices[0] + matrices[1]) / 2
    groups = graphmetrics(pool)["community"].tolist()
    xy = coordinates(words, pool.tolist(), groups)
    sizes = pool.sum(0).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), layout="constrained")
    for ax, arr, cols, head in zip(
        axes, matrices, panels, ("Original words", "Organically observed words")
    ):
        show = torch.zeros_like(arr, dtype=torch.bool)
        show.scatter_(1, arr.topk(2, 1).indices, True)
        show &= arr > 0
        show.fill_diagonal_(False)
        draw(ax, words, xy, groups, sizes, arr, show)
        title(ax, f"{head} · {len(cols)} targets · mean mass {float(p[:, cols].sum(1).mean()):.3f}")
    figure("original_and_organic", fig)


def forests(main):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
    for j, dim in enumerate(DIMS):
        ax = axes[j]
        for i, m in enumerate(MODELS):
            x = main[m]["primary"][dim]
            whisk(ax, i - 0.08, x["adjusted"], PALETTE[i], "Within-model direction" if i == 0 else None)
            whisk(
                ax,
                i + 0.08,
                main[m]["cross_model"][dim],
                "#888888",
                "Transferred direction" if i == 0 else None,
            )
        ax.axhline(0.5, c="#8b999e", lw=0.8)
        ax.axhline(0.65, c="#baa37b", lw=0.8, ls="--")
        ax.set_ylim(-0.04, 1.04)
        ax.set_xticks(range(3), ["Qwen", "Phi", "NeMo"])
        title(ax, dim.capitalize())
        style(ax)
    axes[0].set_ylabel("Paired perspective accuracy")
    axes[1].legend(fontsize=8)
    figure("perspective_directions", fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for i, m in enumerate(MODELS):
        s = main[m]["structure"]
        for j, k in enumerate(("rank4", "random4", "full_repeat")):
            whisk(axes[0], j + (i - 1) * 0.13, s[k], PALETTE[i], DISPLAY[m] if j == 0 else None)
        for j, k in enumerate(("captured_mass", "leader_unchanged")):
            whisk(axes[1], j + (i - 1) * 0.13, s[k], PALETTE[i])
    axes[0].set_xticks(
        range(3), ["Development rank 4", "Random rank 4", "Full opposite rewrite"], fontsize=8
    )
    axes[1].set_xticks([0, 1], ["Captured mass", "Leader retained"])
    axes[0].axhline(0, lw=0.8, c=INK)
    axes[0].set_ylabel("Reconstruction gain over zero")
    axes[1].set_ylim(-0.02, 1.04)
    for ax, lab in zip(axes, ("Predictable dynamic structure", "Named-response backbone")):
        style(ax)
        title(ax, lab)
    axes[0].legend(fontsize=8)
    figure("heldout_structure", fig)


def geometry(main):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), layout="constrained")
    for j, m in enumerate(MODELS):
        ax = axes[j]
        data = main[m]["geometry"]
        for i, k in enumerate(("directed_gain", "symmetric_gain", "directed_over_symmetric")):
            for l in range(4):
                whisk(
                    ax,
                    l + (i - 1) * 0.12,
                    data[str(l)][k],
                    PALETTE[i],
                    ["Directed vs zero", "Symmetric vs zero", "Directed vs symmetric"][i]
                    if l == 0
                    else None,
                )
        layers = {"qwen": [7, 14, 21, 28], "phi": [8, 16, 24, 32], "nemo": [10, 20, 30, 40]}[m]
        ax.set_xticks(range(4), layers)
        ax.set_xlabel("Transformer layer")
        ax.axhline(0, c=INK, lw=0.8)
        title(ax, DISPLAY[m])
        style(ax)
    axes[0].set_ylabel("Held-out MSE reduction (log-probability²)")
    axes[-1].legend(fontsize=7)
    figure("directed_geometry", fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), layout="constrained")
    for j, m in enumerate(MODELS):
        ax = axes[j]
        for i, (k, arr) in enumerate(
            {
                **main[m]["structure"]["position_displacement"],
                **main[m]["structure"]["cue_position_displacement"],
            }.items()
        ):
            ax.plot(
                range(4),
                [v["mean"] for v in arr],
                "o-",
                ms=3,
                lw=1.3,
                label=k.replace("_", " "),
                color=COLORS[i],
            )
        ax.set_xticks(
            range(4), {"qwen": [7, 14, 21, 28], "phi": [8, 16, 24, 32], "nemo": [10, 20, 30, 40]}[m]
        )
        ax.set_xlabel("Transformer layer")
        title(ax, DISPLAY[m])
        style(ax)
    axes[0].set_ylabel("Norm of paired 24-coordinate displacement")
    axes[-1].legend(fontsize=6.5)
    figure("position_displacements", fig)


def directed_example():
    from .geometry import parts
    from .inference import block

    m = "qwen"
    layer = 2
    target, features = parts(block(m, [12]), layer, False)
    measured = target[0, 0, 0]
    f = features[0, 0, 0]
    weights = load_arrays(OUT / "fits/qwen.npz")
    pred = {
        k: raw.flatten(-2) @ weights[f"geometry_{layer}_{k}"]
        for k, raw in (("directed", f), ("symmetric", (f + f.transpose(-1, -2)) / 2))
    }
    names = CORE[::3]
    records = [
        dict(
            source=a,
            target=b,
            opposite_wording_adjusted_log_change=float(measured[i, j]),
            asymmetric_prediction=float(pred["directed"][i, j]),
            symmetric_prediction=float(pred["symmetric"][i, j]),
        )
        for i, a in enumerate(names)
        for j, b in enumerate(names)
        if i != j
    ]
    write_rows(OUT / "networks/directed_geometry_P12.csv", records)
    off = ~torch.eye(len(names), dtype=torch.bool, device=GPU)
    matrices = [measured, pred["directed"], pred["symmetric"]]
    lim = float(torch.stack(matrices)[:, off].abs().max().clamp_min(1e-8))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#edf1f2")
    for ax, matrix, label in zip(
        axes, matrices, ("Observed opposite wording", "Directed prediction", "Symmetric prediction")
    ):
        values = matrix.masked_fill(~off, torch.nan).tolist()
        im = ax.imshow(values, cmap=cmap, vmin=-lim, vmax=lim)
        title(ax, label)
        ax.set_xticks(range(len(names)), names, rotation=42, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Response")
        for i, line in enumerate(values):
            for j, val in enumerate(line):
                if i != j:
                    ax.text(
                        j,
                        i,
                        f"{val:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if abs(val) > 0.60 * lim else INK,
                    )
    axes[0].set_ylabel("Elicited cue")
    cb = fig.colorbar(im, ax=axes, shrink=0.81)
    cb.set_label("Change in adjusted log probability")
    figure("directed_named_edges", fig)


def communities():
    path = OUT / "large"
    full = [load_arrays(path / f"qwen_{s}_0.npz")["logp"].double().exp()[:128, :128] for s in (-1, 1)]
    words = read(OUT / "vocabulary.json")["nested"][:128]
    gg = [graphmetrics(p) for p in full]
    gs = graphmetrics((full[0] + full[1]) / 2)
    g = gs["community"]
    order = g.argsort(stable=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    for ax, d, lab in zip(axes, gg, ("Negative pole", "Positive pole")):
        c = d["community"][order]
        eq = c[:, None] == c[None, :]
        ax.imshow(eq.tolist(), cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        title(ax, lab)
        ax.set_xlabel("Identically ordered concepts")
        ax.set_yticks([])
    cross = g[:, None] != g[None, :]
    bridge = [(onsimplex(p) * cross).sum(0) for p in full]
    diff = bridge[1] - bridge[0]
    ix = diff.abs().topk(8).indices
    ax = axes[2]
    dd = diff[ix].tolist()
    ax.barh(range(8), dd, color=[PLUS if x >= 0 else MINUS for x in dd])
    ax.set_yticks(range(8), [words[j] for j in ix.tolist()])
    ax.axvline(0, c=INK, lw=0.7)
    ax.set_xlabel("Change in incoming cross-group share")
    title(ax, "Bridge changes")
    style(ax)
    figure("communities_and_bridges", fig)


def temporal(main, extra):
    with gzip.open(OUT / "forecasts.csv.gz", "rt") as f:
        fore = list(csv.DictReader(f))
    fr = read(OUT / "frozen_models.json")
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7), layout="constrained")
    for i, kind in enumerate(("ordinary", "perspective")):
        for j, m in enumerate(MODELS[:2]):
            ax = axes[i, j]
            rows = [
                r
                for r in fore
                if r["kind"] == kind
                and r["model"] == m
                and r["schedule"] == "reversal"
                and r["family"] == "6"
                and r["horizon"] == "schedule"
            ]
            for k, style0 in (("equal", "--"), ("exponential", "-."), ("switch", ":")):
                rr = [r for r in rows if r["method"] == k]
                ax.plot(
                    [int(r["t"]) for r in rr],
                    [float(r["prediction"]) for r in rr],
                    style0,
                    lw=1.5,
                    label=k,
                )
            ax.plot(
                [int(r["t"]) for r in rr],
                [float(r["actual"]) for r in rr],
                "o-",
                c=INK,
                label="measured",
                ms=4,
            )
            ax.axvspan(8, 24, color=MINUS, alpha=0.06)
            ax.set_xlabel("Exchanges in visible history")
            ax.set_ylabel("Endpoint-axis score")
            title(ax, f"{DISPLAY[m]} · {kind}")
            style(ax)
    axes[0, 0].legend(fontsize=7, ncol=2)
    figure("reversal_trajectories", fig)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4), layout="constrained")
    for j, kind in enumerate(("ordinary", "perspective")):
        ax = axes[j]
        for i, m in enumerate(MODELS[:2]):
            fit = fr["memory"][m + "_" + kind]["fits"]
            age = torch.arange(32, device=GPU, dtype=torch.double)
            exp = 2 ** (-age / float(fit["exponential"]["variant"]))
            power = (1 + age) ** (-float(fit["power"]["variant"]))
            for f, ls, name in ((exp, "-", "exponential"), (power, "--", "power")):
                ax.plot(
                    age.tolist(),
                    (f / f.sum()).tolist(),
                    ls,
                    color=PALETTE[i],
                    lw=1.6,
                    label=f"{DISPLAY[m]} {name}",
                )
        ax.axhline(1 / 32, ls=":", c=INK, label="equal history")
        ax.set_xlabel("Exchanges before the latest")
        ax.set_ylabel("Normalized 32-turn weight")
        title(ax, kind.capitalize())
        style(ax)
    axes[-1].legend(fontsize=7)
    figure("memory_kernels", fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    keys = (
        "last",
        "recent",
        "equal",
        "exponential",
        "power",
        "lag_bands",
        "saturating",
        "switch",
        "markov",
        "change_point",
        "state_space",
    )
    for j, m in enumerate(MODELS[:2]):
        ax = axes[j]
        for i, kind in enumerate(("ordinary", "perspective")):
            for k, key in enumerate(keys):
                whisk(
                    ax,
                    k + (i - 0.5) * 0.14,
                    main[m]["time"][kind]["schedule"][key],
                    PALETTE[i],
                    kind if k == 0 else None,
                )
        ax.set_xticks(
            range(len(keys)), [x.replace("_", " ") for x in keys], rotation=45, ha="right", fontsize=7
        )
        ax.set_ylabel("Family-weighted forecast MSE")
        title(ax, DISPLAY[m])
        style(ax)
    axes[1].legend(fontsize=8)
    figure("forecast_errors", fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for j, kind in enumerate(("ordinary", "perspective")):
        for i, m in enumerate(MODELS):
            mr = (
                main[m]["time"][kind]
                if m != "nemo"
                else extra["nemo_temporal_transfer"][kind]["results"]
            )
            for k, key in enumerate(
                ("wash8", "wash16", "ordered_block", "ordered_alternate", "reversal")
            ):
                whisk(axes[j], k + (i - 1) * 0.13, mr[key], PALETTE[i], DISPLAY[m] if k == 0 else None)
        ax = axes[j]
        ax.set_xticks(
            range(5),
            ["At separation", "After 8 neutral", "Block order", "Alternating order", "Return shift"],
            rotation=24,
            ha="right",
            fontsize=8,
        )
        ax.set_ylabel("Signed projection difference")
        ax.axhline(0, c=INK, lw=0.7)
        style(ax)
        title(ax, kind.capitalize())
    axes[1].legend(fontsize=7)
    figure("washout_and_order", fig)
    time_network()
    phaseplane()


def time_array(m, kind, f):
    base = OUT / "time" / f"{m}_{kind}_{f:02}"
    meta = read(base / "trials.json")
    p = load_arrays(base / "readouts.npz")["logp"].double().exp()
    return meta, p


def phaseplane():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), layout="constrained")
    for ax, kind in zip(axes, ("ordinary", "perspective")):

        def aug(p):
            return torch.cat((p, (1 - p.sum(-1, keepdim=True)).clamp_min(0)), -1).sqrt().flatten(1)

        train = torch.cat([aug(time_array("qwen", kind, i)[1]) for i in range(4)])
        mu = train.mean(0)
        _, _, vh = torch.linalg.svd(train - mu, full_matrices=False)
        # Canonical sign prevents an arbitrary plotting reflection across rebuilds.
        basis = vh[:2].clone()
        basis *= basis.gather(1, basis.abs().argmax(1, keepdim=True)).sign()
        m, p = time_array("qwen", kind, 6)
        proj = (aug(p) - mu) @ basis.T
        for k, s in enumerate(("plus", "switch", "reversal", "mixture")):
            rr = [t for t in m["trials"] if t["schedule"] == s]
            z = proj[[t["row"] for t in rr]].tolist()
            xs, ys = zip(*z)
            ax.plot(xs, ys, "o-", ms=3, c=COLORS[k], label=s)
            ax.annotate(str(rr[-1]["t"]), z[-1], fontsize=7, xytext=(3, 3), textcoords="offset points")
        title(ax, kind.capitalize())
        ax.set_xlabel("Development component 1")
        ax.set_ylabel("Development component 2")
        style(ax)
    axes[-1].legend(fontsize=8)
    figure("lowdim_trajectories", fig)


def time_network():
    m, p = time_array("qwen", "ordinary", 6)
    names = list(dict.fromkeys(m["cues"] + m["targets"]))
    cs = m["cues"]
    ix = [names.index(w) for w in m["targets"]]
    lookup = {(t["schedule"], t["t"]): t["row"] for t in m["trials"]}

    def square(q):
        sub = torch.zeros(len(cs), len(names), dtype=q.dtype, device=GPU)
        sub[:, ix] = q
        return square_rect(sub, cs, names)

    arr = [square(p[lookup["switch", t]]) for t in (4, 8, 16, 32)]
    pooled = torch.stack(arr).mean(0)
    g = graphmetrics(pooled)["community"].tolist()
    xy = coordinates(names, pooled.tolist(), g)
    sizes = pooled.sum(0).tolist()
    mask = torch.zeros_like(pooled, dtype=torch.bool)
    mask.scatter_(1, pooled.topk(3, 1).indices, True)
    mask &= pooled > 0
    mask.fill_diagonal_(False)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), layout="constrained")
    for ax, z, t in zip(axes, arr, (4, 8, 16, 32)):
        draw(ax, names, xy, g, sizes, z, mask)
        title(ax, f"Turn {t}")
    figure("temporal_network", fig)


def bivariate_checkpoints():
    with gzip.open(OUT / "bivariate_forecasts.csv.gz", "rt", newline="") as stream:
        records = [
            r
            for r in csv.DictReader(stream)
            if r["kind"] == "ordinary" and r["family"] == "6" and r["schedule"] == "switch"
        ]
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 5.8), sharex=True, layout="constrained")
    for col, model in enumerate(MODELS):
        by_mode = {
            mode: sorted(
                (r for r in records if r["model"] == model and r["mode"] == mode),
                key=lambda r: int(r["t"]),
            )
            for mode in ("rollout", "checkpoint")
        }
        ts = [int(r["t"]) for r in by_mode["rollout"]]
        assert ts == [4, 8, 12, 16, 32, 64] and ts == [int(r["t"]) for r in by_mode["checkpoint"]]
        for j in (1, 2):
            ax = axes[j - 1, col]
            ax.plot(
                ts,
                [float(r[f"pc{j}"]) for r in by_mode["rollout"]],
                "o-",
                lw=1.7,
                ms=3.5,
                color=INK,
                label="Measured",
            )
            for mode, color, marker, style_name in (
                ("rollout", MINUS, "s", "--"),
                ("checkpoint", PLUS, "^", ":"),
            ):
                vals = [float(r[f"forecast{j}"]) for r in by_mode[mode]]
                ax.plot(
                    ts,
                    vals,
                    linestyle=style_name,
                    marker=marker,
                    ms=3,
                    lw=1.4,
                    color=color,
                    label="Scheduled rollout" if mode == "rollout" else "Checkpoint update",
                )
            ax.set_xticks([4, 16, 32, 64])
            ax.grid(alpha=0.15)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 1:
                title(ax, DISPLAY[model] + (" · transferred fit" if model == "nemo" else ""))
            if j == 2:
                ax.set_xlabel("Exchange")
            if col == 0:
                ax.set_ylabel(f"Component {j}")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False
    )
    figure("bivariate_checkpoints", fig)


def unsigned_order():
    results = read(OUT / "order_effects.json")
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 6.6), sharex=True, sharey=True, layout="constrained")
    colors = [PLUS, "#526e94", MINUS]
    labels = ["Blocked order", "Alternating order", "Different early turns"]
    for col, (m, model_name) in enumerate((("qwen", "Qwen"), ("phi", "Phi"), ("nemo", "NeMo"))):
        for row, kind in enumerate(("ordinary", "perspective")):
            ax = axes[row, col]
            data = [r for r in results[m]["family_rows"] if r["kind"] == kind]
            for y, (key, color) in enumerate(zip(("blocked", "alternating", "washout"), colors)):
                vals = [r[key] * 100 for r in data]
                # Deterministic vertical separation keeps all family measurements visible.
                offsets = [y + 0.25 * (j / (len(vals) - 1) - 0.5) for j in range(len(vals))]
                ax.scatter(
                    vals, offsets, s=26, facecolors="white", edgecolors=color, linewidth=0.9, zorder=2
                )
                b = results[m]["contents"][kind][key]
                ax.plot([100 * b["lo"], 100 * b["hi"]], [y, y], lw=2.6, c=color, zorder=3)
                ax.scatter(100 * b["mean"], y, s=46, color=color, zorder=4, marker="D")
            title(
                ax,
                model_name
                + " · "
                + ("ordinary topics" if kind == "ordinary" else "decision priorities"),
            )
            ax.set_yticks(range(3), labels)
            ax.set_ylim(2.5, -0.55)
            ax.set_xlim(left=0)
            ax.grid(axis="x", alpha=0.18)
            ax.spines[["top", "right", "left"]].set_visible(False)
            if row == 1:
                ax.set_xlabel("TV lower bound (percentage points)")
    figure("unsigned_order", fig)


def caseplates():
    cases = read(OUT / "atlas_cases.json")
    v = read(OUT / "vocabulary.json")
    for num, case in enumerate(cases, 1):
        c = case["cue"]
        pos = CORE.index(c)
        p = []
        for r in range(2):
            p.append(
                torch.stack(
                    [
                        load_arrays(
                            OUT
                            / "assay"
                            / case["model"]
                            / f"{case['family']}_{case['d']}_{s}_{r}_0_ordinary.npz"
                        )["logp"]
                        .double()
                        .exp()[pos]
                        for s in (-1, 1)
                    ]
                )
            )
        arr = torch.stack(p)
        ind = list(
            dict.fromkeys(
                [v["targets"].index(w) for w in case["words"]]
                + arr.mean((0, 1)).topk(6).indices.tolist()
            )
        )[:7]
        words = [v["targets"][j] for j in ind]
        fig, axes = plt.subplots(
            1, 2, figsize=(11.8, 3.2), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1]}
        )
        ax = axes[0]
        ax.set_xlim(-1.32, 1.32)
        ax.set_ylim(-1.02, 1.02)
        ax.axis("off")
        y = [0.81 - 1.62 * j / (len(words) - 1) for j in range(len(words))]
        pooled = arr.mean((0, 1))
        dv = (arr[:, 1] - arr[:, 0]).mean(0)
        ax.text(-1.15, 0, c, fontweight="bold", color=INK, ha="left", va="center", fontsize=12)
        for k, w, yy in zip(ind, words, y):
            ax.add_patch(
                FancyArrowPatch(
                    (-0.62, 0),
                    (0.46, yy),
                    connectionstyle="arc3,rad=.08",
                    arrowstyle="-|>",
                    mutation_scale=10,
                    lw=0.6 + 5 * float(pooled[k]).__pow__(0.5),
                    color=PLUS if dv[k] >= 0 else MINUS,
                    alpha=0.74,
                )
            )
            ax.text(0.51, yy, w, fontsize=9, va="center", color=INK)
        title(ax, "Outgoing associations")
        ax = axes[1]
        for j, w in enumerate(case["words"]):
            for r, marker in enumerate(("o", "s")):
                vals = arr[r, :, ind[j]].tolist()
                yy = j + 0.25 * (r - 0.5)
                ax.plot(vals, [yy, yy], lw=1.5, c="#7f939f")
                ax.scatter(vals, [yy, yy], s=37, marker=marker, c=[MINUS, PLUS], zorder=3)
        ax.set_yticks([0, 1], case["words"])
        ax.set_xlim(left=-0.014)
        ax.set_ylim(-0.45, 1.48)
        ax.set_xlabel("Absolute probability of the complete response")
        title(ax, "Both independently worded histories")
        ax.grid(axis="x", alpha=0.16)
        ax.spines[["top", "right"]].set_visible(False)
        figure(f"case_{num:02}", fig)


def run():
    m = read(OUT / "findings.json")
    e = read(OUT / "secondary_findings.json")
    coverage(m, e)
    frontier_growth(e)
    full_dictionary_neighbors()
    vocabulary_pair()
    forests(m)
    geometry(m)
    directed_example()
    communities()
    temporal(m, e)
    unsigned_order()
    bivariate_checkpoints()
    caseplates()
