"""Family-level primary and secondary figures, built from the published analysis tables."""

from .diagrams import *
from .network_stats import correlation


def interval(ax, x, row, color, scale=1.0, label=None, vertical=True, mark="o"):
    if row["n"] == 0:
        return
    center = row["mean"] * scale
    lo = row["lo"] * scale
    hi = row["hi"] * scale
    if vertical:
        (line,) = ax.plot([x, x], [lo, hi], color=color, lw=1.5)
        point = ax.scatter(x, center, c=color, marker=mark, s=32, label=label, zorder=3)
    else:
        (line,) = ax.plot([lo, hi], [x, x], color=color, lw=1.6)
        point = ax.scatter(center, x, c=color, marker=mark, s=32, label=label, zorder=3)
    return line, point


def names(key):
    k, mode = key.split(".")
    terms = {
        "out": "Forward one hop",
        "in": "Reverse one hop",
        "two": "Two-hop walk",
        "diffusion": "Diffusion",
        "community": "Within community",
        "harmonic": "Harmonic interpolation",
        "nuisance": "Joint lexical/profile controls",
        "uniform": "Mean cue change",
        "marginal": "Source + destination",
        "semantic": "Semantic neighbors",
        "profile": "Response-profile neighbors",
        "blend": "Forward + mean",
        "semantic_blend": "Semantic + mean",
        "profile_blend": "Profile + mean",
        "ridge": "Ridge regression",
        "lowrank": "Low-rank regression",
        "crossridge": "Cross-wording ridge",
        "graph_ridge": "Directed graph-prior ridge",
        "uniform_ridge": "Mean-prior ridge",
        "semantic_ridge": "Semantic-prior ridge",
        "profile_ridge": "Profile-prior ridge",
        "crosslowrank": "Cross-wording low rank",
        "zero": "Zero change",
        "random": "Random neighbors",
    }
    prefix = ""
    if k.startswith("null_"):
        prefix = "Strength null · "
        k = k[5:]
    if k.startswith("label_"):
        prefix = "Label shuffle · "
        k = k[6:]
    return prefix + terms[k] + (" (scaled)" if mode == "neutral_gain" else "")


def primary_charts():
    pri = read(OUT / "primary.json")
    f, axes = page(1, 2, 12.1, 5.0)
    for j, (m, v) in enumerate(pri.items()):
        ax = axes[0, j]
        rows = read(OUT / "calibration" / (m + ".json"))["rows"]
        choice = v["choices"]

        def best(method):
            return sorted(
                (r for r in rows if r["key"].split(".")[0] == method),
                key=lambda r: (-r["validation_accuracy"], r["validation_mse"], r["key"]),
            )[0]["key"]

        keys = list(
            dict.fromkeys(
                [
                    *choice.values(),
                    *map(
                        best,
                        (
                            "semantic",
                            "profile",
                            "nuisance",
                            "marginal",
                            "uniform",
                            "crossridge",
                            "lowrank",
                            "random",
                            "zero",
                        ),
                    ),
                    "label_" + choice["graph"],
                ]
            )
        )
        for i, k in enumerate(keys):
            col = (
                TEAL
                if k == choice["graph"]
                else RUST
                if k == choice["baseline"]
                else PURPLE
                if k == choice["null"]
                else GRAY
            )
            line, point = interval(ax, i, v["methods"][k]["accuracy"], col, 100, vertical=False)
            line.set_gid(f"accuracy-{m}-{k}-interval")
            point.set_gid(f"accuracy-{m}-{k}-point")
        ax.axvline(50, c="#6F7C80", ls="--", lw=0.85)
        ax.set_yticks(range(len(keys)), [names(k) for k in keys], fontsize=8)
        ax.set(
            xlabel="Correct family order assignments (%)",
            xlim=(
                max(0, min(45.0, min(v["methods"][k]["accuracy"]["lo"] * 100 for k in keys) - 5)),
                101,
            ),
        )
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.18)
        story(ax, SUBJECT[m])
    save(f, "competing_methods")
    f, axes = page(2, 2, 12, 7.2)
    for j, (m, v) in enumerate(pri.items()):
        a = axes[0, j]
        tab = read_rows(OUT / "tables" / (m + "_primary.csv"))
        sets = {}
        for tag, k in v["choices"].items():
            rows = [r for r in tab if r["method"] == k and r["natural"] == "True"]
            sets[tag] = tensor([float(r["margin"]) for r in rows])
            # Scale margins by a fixed unit before a sign-preserving display transform.
            t = sets[tag]
            coord = torch.sign(t) * torch.log10(1 + t.abs() * 1e6)
            sx = coord.sort().values
            cdf = torch.arange(1, len(t) + 1, device=GPU) / len(t)
            a.step(
                sx.tolist(),
                cdf.tolist(),
                where="post",
                label=tag,
                color={"graph": TEAL, "baseline": RUST, "null": PURPLE}[tag],
            )
        a.axvline(0, color="#768487", ls="--", lw=0.7)
        a.set(xlabel="Signed log₁₀(1 + 10⁶ |margin|)", ylabel="Fraction of families")
        a.legend(loc="lower right", frameon=False)
        story(a, SUBJECT[m] + " · family margins")
        b = axes[1, j]
        nat = v["populations"]["natural"]
        for i, k in enumerate(("baseline_gain", "null_gain")):
            line, point = interval(b, i, nat[k], (RUST, PURPLE)[i], 100, vertical=False)
            line.set_gid(f"gain-{m}-{k}-interval")
            point.set_gid(f"gain-{m}-{k}-point")
        b.set_yticks([0, 1], ["Graph − non-network", "Graph − strength null"])
        b.set_ylim(1.8, -0.8)
        b.axvline(0, lw=0.8, color=INK)
        b.axvline(3, lw=0.8, ls=":", color="#67777b")
        b.set_xlabel("Paired accuracy difference (percentage points)")
        story(b, "Family-bootstrap intervals")
    save(f, "family_distributions")


def structural():
    whole = read(OUT / "structure.json")
    cov = read(OUT / "covariates.json")
    f, a = page(1, 3, 12.6, 4.3)
    roles = ["participation", "betweenness", "pagerank", "clustering", "reciprocity"]
    groups = ["edge", "block", "random", "strength_stratified", "semantic", "random_graph"]
    for j, (m, v) in enumerate(whole.items()):
        x = j * 0.19 - 0.095
        color = MODEL_COL[m]
        for i, k in enumerate(("node", "community", "edge")):
            interval(
                a[0, 0],
                i + x,
                v["components"][k]["signed"],
                color,
                1e6,
                SUBJECT[m] if i == 0 else None,
                False,
            )
        for i, k in enumerate(groups):
            interval(a[0, 1], i + x, v["communities"][k], color, vertical=False)
        for i, k in enumerate(roles):
            interval(
                a[0, 2],
                i + x,
                cov[m]["partial_role"][k]["signed_contribution"],
                color,
                vertical=False,
            )
    for ax, labels, title, xlab in zip(
        a[0],
        (
            ["Source + destination", "Ordered communities", "Remaining edges"],
            [
                "Individual edges",
                "Reference communities",
                "Random groups",
                "Strength matched",
                "Semantic groups",
                "Null-graph groups",
            ],
            ["Participation", "Betweenness", "PageRank", "Clustering", "Reciprocity"],
        ),
        ["Reproducible signed score", "Rewrite agreement", "Adjusted role association"],
        ["Margin × 10⁶ per cue", "Mean cross-wording cosine", "Partial cue correlation"],
    ):
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color=GRAY, lw=0.7)
        ax.set_xlabel(xlab)
        story(ax, title)
    a[0, 0].legend(frameon=False, loc="best", fontsize=8)
    save(f, "decomposition_roles")


def curves():
    robustness = read(OUT / "robustness.json")
    finite = read(OUT / "finite.json")
    colors = [TEAL, RUST, PURPLE, "#697C30", "#537999"]
    f, axes = page(2, 3, 13.5, 6.7)
    for i, m in enumerate(CFG["models"]):
        for j, policies in enumerate(
            (
                ("random_nodes", "strength", "bridges", "peripheral", "development_contribution"),
                ("random_probes", "bridge_probes", "development_probes"),
                ("empirical", "neutral_prior", "neighbor_regularized"),
            )
        ):
            ax = axes[i, j]
            for z, k in enumerate(policies):
                if j < 2:
                    vals = [r for r in robustness[m] if r["policy"] == k]
                    xs = [100 * r["fraction"] if j == 0 else r["budget"] for r in vals]
                    ys = [r["accuracy"] for r in vals]
                else:
                    items = finite[m]["budgets"]
                    xs = [int(key) for key in items]
                    ys = [item[k]["graph_accuracy"] for item in items.values()]
                lab = k.replace("_", " ").replace("nodes", "").replace("probes", "").strip()
                ax.plot(xs, [100 * y["mean"] for y in ys], ".-", label=lab, c=colors[z], lw=1.3)
                if z == 0:
                    ax.fill_between(
                        xs,
                        [100 * y["lo"] for y in ys],
                        [100 * y["hi"] for y in ys],
                        color=colors[z],
                        alpha=0.12,
                    )
            ax.axhline(50, color=GRAY, lw=0.8, ls="--")
            ax.set_ylim(20, 102)
            ax.grid(axis="y", alpha=0.15)
            ax.set_ylabel(SUBJECT[m] + "\nCorrect (%)" if j == 0 else "Correct (%)")
            if j == 2:
                ax.set_xscale("log", base=4)
                ax.set_xticks(xs, [str(x) for x in xs])
            if i == 0:
                story(
                    ax,
                    [
                        "Concept deletion",
                        "Independent source-probe budget",
                        "Sampled responses per cue",
                    ][j],
                )
            if i == 1:
                ax.set_xlabel(
                    [
                        "Concepts removed (%)",
                        "Probes offered across partitions",
                        "Draws per cue, per history",
                    ][j]
                )
            ax.legend(frameon=False, fontsize=6.9, ncols=2 if j == 0 else 1, loc="lower left")
    save(f, "robustness_budgets")
    f, axes = page(2, 2, 11.7, 6.1)
    for i, m in enumerate(CFG["models"]):
        ax = axes[i, 0]
        rs = robustness[m]
        indexed = [r for r in rs if r["policy"] == "remove_community"]
        for r in indexed:
            interval(ax, r["community"] + 1, r["paired_change"], MODEL_COL[m], 100)
        ax.axhline(0, color=GRAY, lw=0.8)
        ax.set_xlabel("Reference community removed")
        ax.set_ylabel("Paired change (pp)")
        story(ax, SUBJECT[m] + " · entire communities")
        ax = axes[i, 1]
        for c, k in enumerate(("random_edges", "strong_edges")):
            rs0 = [r for r in rs if r["policy"] == k]
            ax.plot(
                [r["fraction"] * 100 for r in rs0],
                [r["accuracy"]["mean"] * 100 for r in rs0],
                ".-",
                label=k.replace("_", " "),
                c=colors[c],
            )
        ax.set(xlabel="Directed links removed (%)", ylabel="Correct (%)", ylim=(20, 102))
        ax.axhline(50, ls="--", lw=0.8, color=GRAY)
        ax.legend(frameon=False)
        story(ax, "Neutral reference edge deletions")
    save(f, "edge_community_removal")


def temporal_charts():
    data = read(OUT / "temporal.json")
    f, axes = page(2, 3, 12.8, 6.2)
    measures = [
        ("TV", "Absolute order displacement", "Total variation"),
        ("rewrite_edge", "Edge agreement", "Rewrite cosine"),
        ("rewrite_community", "Community agreement", "Rewrite cosine"),
        ("graph_accuracy", "Disjoint-cue recovery", "Correct (%)"),
        ("boundary_ari", "Boundary stability", "Adjusted Rand index"),
        ("centrality_persistence", "Incoming-strength persistence", "Correlation with lag 0"),
    ]
    for ax, (k, title, yl) in zip(axes.flat, measures):
        for m, v in data.items():
            vals = [r["complete"][k] for r in v["curves"]]
            if not vals[0]["n"]:
                continue
            x = list(range(len(vals)))
            factor = 100 if k == "graph_accuracy" else 1
            ax.plot(
                x,
                [r["mean"] * factor for r in vals],
                ".-",
                lw=1.5,
                color=MODEL_COL[m],
                label=SUBJECT[m],
            )
            ax.fill_between(
                x,
                [r["lo"] * factor for r in vals],
                [r["hi"] * factor for r in vals],
                alpha=0.10,
                color=MODEL_COL[m],
            )
        ax.set_xticks(range(len(CFG["lags"])), CFG["lags"])
        ax.set_xlabel("Common intervening exchanges")
        ax.set_ylabel(yl)
        story(ax, title)
        if k == "graph_accuracy":
            ax.axhline(50, color=GRAY, lw=0.8, ls="--")
    axes[0, 0].legend(frameon=False, fontsize=8)
    save(f, "discrete_lags")


def run(args, device):
    if args not in ([], ["primary"]):
        raise ValueError(args)
    init()
    primary_charts()
    if args == ["primary"]:
        return
    structural()
    curves()
    temporal_charts()
