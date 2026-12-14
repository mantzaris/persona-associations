"""Rebuild measured network plates, diagnostics and the figure catalogue on the isolated Ada."""

from . import charts, graphs, supplement, forecasts
from .drawing import *
from .study import MODELS, getgroup
from .cohort import time_data, history_features
from .statistics import stat
from .design import LAGS
from .theory import measures


def atlas(args, device):
    setup()
    result = read(OUT / "findings.json")
    cal = read(OUT / "calibration.json")["models"]
    secondary = supplement.compute()
    names, xy, comm, size, summaries = graphs.build()
    cards = []

    def add(f, name, title, section, caption):
        save(f, name)
        cards.append(dict(file=name, title=title, section=section, caption=caption))

    def network(ax, words, values, mask, **kw):
        n = len(words)
        probability_graph(ax, words, xy[:n], comm[:n], size[:n], values, mask, **kw)

    for m in ("qwen", "phi"):
        ns, values = graphs.square(m)
        a, b = values[:2]
        mask = graphs.k_mask(a, 3) | graphs.k_mask(b, 3)
        f, axes = grid(2, 6.25, 12.6)
        for ax, arm, value in zip(axes[0], ("AB", "BA"), (a, b)):
            network(ax, ns, value, mask, label_count=24)
            ax.set_title(LABEL[m] + " · " + arm, fontsize=14)
        add(
            f,
            "net_pair_" + m,
            LABEL[m] + " after the same factual answer",
            "Paired directed networks",
            f"The first wording of the Recife weather and photo-archive conversation ends in eight identical neutral exchanges and the digit 3. Each arrow is an absolute, terminated response probability. The same {int(mask.sum())} arrows, 64 positions, node sizes, edge-width scale and six pooled network groups appear in both panels. Each source contributes the union of its three largest nonself edges in either arm.",
        )
    f, axes = grid(3, 4.5, 14)
    communities = []
    strength = []
    strong = []
    group_vals = {}
    diag = {}
    for ax, m in zip(axes[0], MODELS):
        ns, v = graphs.square(m)
        a, b, c, d = v
        n = len(ns)
        off = ~torch.eye(n, dtype=torch.bool, device=GPU)
        change = a - b
        rep = c - d
        err = cal[m]["precision"]["per_edge_max"]
        agree = (change * rep > 0) & (change.abs() > 2 * err) & (rep.abs() > 2 * err) & off
        show = agree & graphs.k_mask(torch.minimum(change.abs(), rep.abs()), 2)
        network(ax, ns, change, show, label_count=14, difference=True, scale=0.08)
        ax.set_title(f"{LABEL[m]} · {int(show.sum())} displayed")
        member = torch.nn.functional.one_hot(comm[:n], 6).double()
        counts = member.sum(0)
        group = (member.T @ change @ member) / counts.clamp_min(1)[:, None]
        group_vals[m] = group
        for i in range(6):
            for j in range(6):
                communities.append(
                    dict(
                        model=m,
                        source_group=i + 1,
                        target_group=j + 1,
                        sources=int(counts[i]),
                        mean_AB=float((member.T @ a @ member)[i, j] / counts[i].clamp_min(1)),
                        mean_BA=float((member.T @ b @ member)[i, j] / counts[i].clamp_min(1)),
                        difference=float(group[i, j]),
                    )
                )
        inc = change.mean(0)
        neg = (1 - b.sum(1)).mean()
        pos = (1 - a.sum(1)).mean()
        mk = (inc - neg > 0) | (inc + pos < 0)
        for j, w in enumerate(ns):
            strength.append(
                dict(
                    model=m,
                    target=w,
                    source_count=n,
                    mean_fixed_change=float(inc[j]),
                    open_lower=float(inc[j] - neg),
                    open_upper=float(inc[j] + pos),
                    open_sign_certified=bool(mk[j]),
                )
            )
        ix = change.abs().masked_fill(~off, -1).flatten().argsort(descending=True)[:4]
        for k in ix.tolist():
            i, j = divmod(k, n)
            strong.append(
                dict(
                    model=m,
                    source=ns[i],
                    target=ns[j],
                    AB=float(a[i, j]),
                    BA=float(b[i, j]),
                    AB2=float(c[i, j]),
                    BA2=float(d[i, j]),
                    mass_AB=float(a[i].sum()),
                    mass_BA=float(b[i].sum()),
                    mass_AB2=float(c[i].sum()),
                    mass_BA2=float(d[i].sum()),
                    calibrated_edge_error=err,
                )
            )
        diag[m] = dict(open_strength_signs_certified=int(mk.sum()), targets=n)
    add(
        f,
        "net_reproducible",
        "Which signed edges survive the second wording?",
        "Supported difference networks",
        "Teal arrows strengthened in AB and rust arrows weakened. Each arrow had the same sign in both rewrites and cleared twice the calibrated per-edge discrepancy in each. For readability we also require the edge to be one of its source’s two largest minimum changes across rewrites. Widths saturate at an 8 percentage point change. The full directed matrices and filters are released.",
    )
    f, axes = grid(3, 4.6, 14)
    for ax, lag in zip(axes[0], (0, 8, 32)):
        ns, v = graphs.square("qwen", lag)
        ns = ns[:32]
        v = v[:2, :32, :32]
        change = v[0] - v[1]
        mask = graphs.k_mask(change.abs(), 2)
        network(ax, ns, change, mask, label_count=13, difference=True, scale=0.08)
        ax.set_title(f"{lag} common exchanges")
    add(
        f,
        "net_time",
        "One topic pair at three common endings",
        "Temporal directed networks",
        "Qwen FP32, first wording, same 32 cue and target words at every checkpoint. Teal arrows represent higher probability in AB and rust arrows higher probability in BA. Each source shows its two largest absolute nonself changes at that time. Coordinates and width scale stay fixed, with width saturating at 8 percentage points. Edge selection here uses one wording.",
    )
    f, axes = grid(3, 4.4)
    limit = max(float(z.abs().max()) for z in group_vals.values()) * 100 or 1
    for ax, m in zip(axes[0], MODELS):
        values = group_vals[m] * 100
        im = ax.imshow(values.tolist(), vmin=-limit, vmax=limit, cmap="BrBG")
        for i in range(6):
            for j in range(6):
                ax.text(
                    j,
                    i,
                    f"{float(values[i, j]):.1f}",
                    ha="center",
                    va="center",
                    fontsize=7.7,
                    color="white" if abs(float(values[i, j])) > 0.66 * limit else INK,
                )
        ax.set(
            xticks=range(6),
            xticklabels=range(1, 7),
            yticks=range(6),
            yticklabels=range(1, 7),
            xlabel="Target group",
            title=LABEL[m],
        )
    axes[0, 0].set_ylabel("Cue group")
    add(
        f,
        "community_flow",
        "Where do groups gain and lose probability?",
        "Directed community flows",
        "Rows are source groups and columns are destination groups. Each cell sums all retained target probabilities and averages over elicited sources in its group, then subtracts BA from AB. Numbers are percentage points. The six illustrated groups use pooled Qwen and Phi probabilities across both orders and wordings. The primary matching analysis uses groups learned on development families. NeMo uses their 32-node subset. Diagonals include within-group movement.",
    )
    f, axes = grid(3, 4.3, 14)
    theta = torch.arange(6, device=GPU, dtype=torch.double) * math.tau / 6
    positions = 0.82 * torch.stack((theta.cos(), theta.sin()), 1)
    groups = torch.arange(6, device=GPU)
    fixed_sizes = torch.stack([size[comm == i].sum() for i in range(6)])
    examples = [names[int(size.masked_fill(comm != g, -torch.inf).argmax())] for g in range(6)]
    labels = [f"G{i + 1} {w}" for i, w in enumerate(examples)]
    exports = read(graphs.NET / "exports.json")
    for ax, m in zip(axes[0], MODELS):
        ns, v = graphs.square(m)
        member = torch.nn.functional.one_hot(comm[: len(ns)], 6).double()
        counts = member.sum(0).clamp_min(1)
        vg = torch.stack([(member.T @ p @ member) / counts[:, None] for p in v])
        diff = vg[0] - vg[1]
        mask = graphs.k_mask(diff.abs(), 2) & (diff != 0)
        probability_graph(
            ax,
            labels,
            positions,
            groups,
            fixed_sizes,
            diff,
            mask,
            difference=True,
            label_count=6,
            scale=0.003,
            log_reference=0.00001,
        )
        ax.set_title(f"{LABEL[m]} · max {100 * float(diff[mask].abs().max()):.3f} pp")
        # A linear aggregate may accumulate per-edge error across a destination community.
        error = cal[m]["precision"]["per_edge_max"] * float(counts.max())
        exports.append(
            graphs.create_gexf(
                m + "_communities",
                labels,
                positions,
                groups,
                fixed_sizes,
                vg,
                mask,
                diff.abs(),
                error,
                "absolute signed change of the mean source-to-group probability; conservative group-level error from maximum target group size",
            )
        )
    put(graphs.NET / "exports.json", exports)
    add(
        f,
        "community_network",
        "A directed view of movement between groups",
        "Community networks",
        "Group labels name the member with the greatest pooled incoming weight. Each source group shows the two largest changes in mean probability sent to other groups. Teal indicates AB gains, rust losses. Widths use one logarithmic scale across architectures and saturate at 0.3 percentage points. Each heading reports the largest displayed absolute change. These exploratory group arrows include changes below numerical uncertainty. Shared node sizes summarize pooled incoming weight. Complete group-to-group probabilities, within-group flows and their differences appear in the adjacent heatmap and CSV.",
    )
    write_rows(graphs.NET / "community_matrix.csv", communities)
    write_rows(graphs.NET / "strength_bounds.csv", strength)
    write_rows(graphs.NET / "large_edges.csv", strong)
    cards.extend(charts.run(result, secondary, cal))
    estimates = read_rows(OUT / "family_estimates.csv")
    for m in MODELS:
        r = [v for v in estimates if v["model"] == m and v["eligible"] == "True"]
        excess = tensor([float(z["excess"]) for z in r])
        eps = cal[m]["precision"]["allowance"]
        # Exploratory paired equivalence: both one-sided median tests retain the numerical allowance.
        tlo = stat(excess + 0.002 - eps)
        thi = stat(0.002 - excess - eps)
        frows = []
        for g in getgroup(m, "evaluation"):
            if not g.eligible():
                continue
            a = [(g.get(arm, rr), g.get(arm, rr, field="bins")) for rr in (0, 1) for arm in ("AB", "BA")]

            def dist(i, j):
                return measures(a[i][0], a[j][0], a[i][1], a[j][1])

            same = [dist(0, 2), dist(1, 3)]
            cross = [dist(0, 3), dist(1, 2)]
            # Conservative sufficient intervals; four pairwise extremizers need not coexist.
            lo = sum(z["prefix_H2"] for z in cross) - sum(z["H2_upper"] for z in same)
            hi = sum(z["H2_upper"] for z in cross) - sum(z["prefix_H2"] for z in same)
            frows.append(dict(family=g.f["id"], lower=float(lo.mean()), upper=float(hi.mean())))
        precision = load_arrays(OUT / "precision" / (m + ("_bf16.npz" if m == "nemo" else "_fp32.npz")))
        from .statistics import matching, h2

        pairm = []
        for field in ("packed_p", "individual_p"):
            p = precision[field]
            pairm.append(
                torch.stack(
                    [matching(p[i], p[i + 1], p[i + 4], p[i + 5], h2) for i in range(0, len(p), 8)]
                )
            )
        matcherr = float((pairm[0] - pairm[1]).abs().max())
        margins = tensor([float(z["matching_margin"]) for z in r])
        diag[m].update(
            median_equivalence_p=max(tlo["sign_p"], thi["sign_p"]),
            entire_distribution_block_larger=sum(float(z["worst_case_excess"]) > 0 for z in r),
            all_output_positive_matches_certified=sum(z["lower"] > 0 for z in frows),
            all_output_negative_matches_certified=sum(z["upper"] < 0 for z in frows),
            matching_outer_bounds=frows,
            calibrated_H2_cost_max_error=matcherr,
            rewrite_margins_above_error=int((margins > matcherr).sum()),
            rewrite_margins_below_minus_error=int((margins < -matcherr).sum()),
            positive_both_sided_R=sum(float(z["block_R"]) > eps for z in r),
        )
    f, axes = grid(3, 4.4)
    metrics = [
        ("stable_top1", "Named top choice fixed"),
        ("weighted_overlap", "Weighted neighborhood overlap"),
        ("signed_cosine", "Signed change cosine"),
        ("signed_correlation", "Signed change correlation"),
        ("order_RDM_rewrite_corr", "Four-condition RSA"),
    ]
    for ax, m in zip(axes[0], MODELS):
        for j, (k, _) in enumerate(metrics):
            interval(ax, j, result[m]["metrics"][k], MODEL_COL[m], horizontal=True)
        ax.axvline(0, c=GREY, lw=0.8)
        ax.set(
            yticks=range(5),
            yticklabels=[w for _, w in metrics],
            xlim=(-1.04, 1.04),
            title=LABEL[m],
            xlabel="Fraction or signed similarity",
        )
        ax.invert_yaxis()
        clean(ax, "x")
    add(
        f,
        "network_stability",
        "Stable neighbors and reproducible changes",
        "Structural resolution",
        "First two rows measure stability of the underlying network within each wording across AB and BA. Last three compare the smaller perturbations or their relational geometry across independently written histories. Intervals resample entire topic families. A stable first choice can coexist with a poorly reproducible change in its probability.",
    )
    dynamics(cards, add, result, cal, diag)
    mechanism(cards, add, secondary)
    galleries(cards, add)
    for arm in ("AB", "BA"):
        cards.append(
            dict(
                file="gephi_qwen_" + arm,
                title="Qwen’s " + arm + " network in Gephi",
                section="Native Gephi plate",
                caption="Native Gephi Toolkit 0.10.1 preview of the F10 Qwen network after eight common turns. The GEXF contains the absolute weight on every displayed directed edge, the other arm’s probability, both rewrite measurements, captured mass and calibrated error. Node positions and node and edge scales are shared across the two plates. Larger print labels prioritize the twelve familiar cues, then pooled incoming strength, subject to collision checks.",
            )
        )
    from .diagnostics import extended_diagnostics

    extended_diagnostics(result, cal, diag)
    put(OUT / "network_diagnostics.json", diag)
    from .bound_tables import build as build_cue_bounds
    from .figure_index import index

    print(build_cue_bounds(), "paired individual-cue uncertainty records", flush=True)
    index(cards)
    put(OUT / "figure_catalog.json", cards)
    print(len(cards), "figure plates", summaries, flush=True)


def dynamics(cards, add, result, cal, diag):
    text = history_features()
    held = {m: time_data(getgroup(m, "evaluation"), text) for m in MODELS}
    dev = [time_data(getgroup(m, "development"), text)["y"] for m in ("qwen", "phi")]
    pool = torch.cat([z.flatten(0, 1) for z in dev])
    _, _, v = torch.linalg.svd(pool, full_matrices=False)
    basis = v[:2]
    basis = basis * torch.where(basis.gather(1, basis.abs().argmax(1)[:, None]) >= 0, 1.0, -1.0)
    f, axes = grid(3, 4.3)
    points = {}
    joint_rows = []
    for m in MODELS:
        y = held[m]["y"]
        coords = y @ basis.T
        points[m] = coords[0]
        joint_rows.extend(
            dict(
                model=m,
                family=f,
                lag=lag,
                coordinate1=float(coords[i, j, 0]),
                coordinate2=float(coords[i, j, 1]),
            )
            for i, f in enumerate(held[m]["ids"])
            for j, lag in enumerate(LAGS)
        )
        diag[m]["joint_2d_energy"] = float(coords.square().sum() / y.square().sum())
    write_rows(OUT / "joint_coordinates.csv", joint_rows)
    limit = 1.16 * max(float(u.abs().max()) for u in points.values()) or 1
    for ax, m in zip(axes[0], MODELS):
        q = points[m].tolist()
        xs, ys = zip(*q)
        ax.axvline(0, c=PALE)
        ax.axhline(0, c=PALE)
        ax.plot(xs, ys, color=MODEL_COL[m], lw=1.5)
        ax.scatter(xs, ys, c=range(8), cmap="viridis", s=32, zorder=3)
        for j, offset in ((0, (-8, 7)), (3, (5, -10)), (7, (8, 6))):
            ax.annotate(
                str(LAGS[j]),
                q[j],
                xytext=offset,
                textcoords="offset points",
                fontsize=8,
                bbox=dict(facecolor="white", linewidth=0, alpha=0.82, pad=0.6),
            )
        ax.set(
            xlim=(-limit, limit),
            ylim=(-limit, limit),
            aspect="equal",
            xlabel="Pooled development coordinate 1",
            title=f"{LABEL[m]} · {100 * diag[m]['joint_2d_energy']:.0f}% energy",
        )
    axes[0, 0].set_ylabel("Pooled development coordinate 2")
    add(
        f,
        "common_coordinates",
        "The same two axes across architectures",
        "Shared projection",
        "A single two-dimensional basis was fitted to the pooled Qwen and Phi development paths and applied unchanged to all held-out architectures. Only the first family is drawn. Marker colors progress from purple at the initial observation to yellow at the last. Labels mark neutral lags 0, 4 and 64. Percentages give total squared held-out path energy captured across all eligible time-course families. The plotted fraction limits the geometric interpretation.",
    )
    f, axes = grid(3, 4.45)
    for ax, m in zip(axes[0], MODELS):
        data = held[m]
        fit = load_arrays(OUT / "fits" / (m + ".npz"))
        s, c = forecasts.predict(data, fit)
        actual = data["y"][:, 1:].square().mean(-1).sqrt()
        x = range(7)
        ss = [stat(actual[:, j]) for j in x]
        ax.fill_between(x, [r["lo"] for r in ss], [r["hi"] for r in ss], color=GREY, alpha=0.18)
        ax.plot(x, [r["mean"] for r in ss], "o-", c=INK, lw=1.8, ms=3, label="Observed")
        loss = cal[m]["forecast"]["validation_checkpoint"]
        for family, col, style in (
            ("exp_", TEAL, "--"),
            ("power_", CLAY, ":"),
            ("two_", SLATE, "-."),
            ("switch_", "#8B6A42", "--"),
        ):
            candidates = [k for k in loss if k.startswith("damp_" + family)]
            best = min(candidates, key=lambda k: loss[k])
            pred = c[best].square().mean(-1).sqrt().mean(0)
            ax.plot(x, pred.tolist(), style, color=col, lw=1.3, label=family.rstrip("_"))
        ax.set(xticks=x, xticklabels=LAGS[1:], xlabel="Identical intervening turns", title=LABEL[m])
        clean(ax)
    axes[0, 0].set_ylabel("RMS signed-root displacement")
    axes[0, 0].legend(fontsize=7, ncol=2)
    add(
        f,
        "competing_dynamics",
        "Four competing responses to elapsed turns",
        "Temporal models",
        "The observed magnitude is the RMS of the signed square-root probability change, including the residual event. The ribbon is a 95% whole-family bootstrap interval. Each predicted curve updates from the previous measured state. The best parameter in each shape class was selected on validation families. The primary test compares full-vector MSE, including signs.",
    )


def mechanism(cards, add, secondary):
    rows = read_rows(OUT / "access_estimates.csv") if (OUT / "access_estimates.csv").exists() else []
    if not rows:
        return
    f, axes = grid(2, 4.9)
    methods = [
        ("full", "Full access"),
        ("suffix_only", "Block at suffix"),
        ("probe_only", "Block at probe"),
        ("both", "Block at both stages"),
        ("equal_early_probe", "Equal-count early keys"),
        ("unrelated_probe", "Unrelated common keys"),
        ("remove", "Remove early block"),
        ("neutral_replace", "Neutral replacement"),
    ]
    for ax, m in zip(axes[0], ("qwen", "phi")):
        for j, (k, _) in enumerate(methods):
            vals = [
                float(r["tv"]) * 100
                for r in rows
                if r["model"] == m
                and r["method"] == k
                and r["valid"] == "True"
                and r["paired_natural"] == "True"
            ]
            ax.scatter(vals, [j + 0.1] * len(vals), color=GREY, s=9, alpha=0.55)
            interval(ax, j, secondary[m]["access"].get(k), MODEL_COL[m], 100, True)
        ax.set(
            yticks=range(8),
            yticklabels=[z for _, z in methods],
            title=LABEL[m],
            xlabel="Blocked-order TV lower bound (pp)",
        )
        ax.invert_yaxis()
        clean(ax, "x")
    add(
        f,
        "access_routes",
        "When does a later token need the earlier text?",
        "Attention intervention",
        "Early keys span the four displaced exchanges. Blocking them during the common suffix still permits the later probe to read them. Blocking only at the probe still permits information to travel through contextualized suffix tokens. Gray marks are validated families that produced the exact factual digit under both the intervention and full access. Color gives family mean and bootstrap interval. Removal changes position, while neutral replacement preserves the original positions.",
    )
    f, axes = grid(2, 3.8)
    names = [
        ("patch_identity", "Identity"),
        ("patch_donor", "Opposite order"),
        ("patch_random", "Matched random"),
        ("patch_control_position", "Unrelated position"),
    ]
    for ax, m in zip(axes[0], ("qwen", "phi")):
        for j, (k, _) in enumerate(names):
            interval(ax, j, secondary[m]["access"].get(k), MODEL_COL[m], 100, True)
        ax.axvline(0, c=GREY, lw=0.8)
        ax.set(
            yticks=range(4),
            yticklabels=[v for _, v in names],
            xlabel="Gain toward donor (pp)",
            title=LABEL[m],
        )
        ax.invert_yaxis()
        clean(ax, "x")
    add(
        f,
        "activation_controls",
        "Replacing one factual-answer representation",
        "Activation replacement",
        "A middle-layer residual at the identical answer token was replaced by the opposite order’s residual. The score measures reduction in TV distance to that donor’s output. Identity and norm-matched random replacements and the same displacement at another position provide controls. Each interval resamples validated held-out families with the exact natural factual digit.",
    )


def galleries(cards, add):
    cases = read(OUT / "cases.json")
    for idx, family in enumerate(families("evaluation")[:4]):
        group = [
            z for z in cases if z["family"] == family["id"] and z["selection"].startswith("prospect")
        ]
        f, axes = grid(3, 4.65, 14)
        for ax, m in zip(axes[0], MODELS):
            rr = [z for z in group if z["model"] == m]
            nt = len(rr)
            for j, z in enumerate(rr):
                for r, (col, off) in enumerate(((TEAL, -0.11), (CLAY, 0.11))):
                    a, b = [100 * s for s in z["cells"][2 * r : 2 * r + 2]]
                    ax.plot([a, b], [j + off, j + off], color=col, lw=2.3)
                    ax.scatter([a], [j + off], s=39, edgecolors=col, facecolors="white", zorder=3)
                    ax.scatter([b], [j + off], s=27, color=col, zorder=3)
            ax.set(
                yticks=range(nt),
                yticklabels=[v["cue"] + " → " + v["target"] for v in rr],
                title=LABEL[m],
                ylim=(nt - 0.5, -0.5),
                xlim=(-3, 103),
                xlabel="Complete response probability (%)",
            )
            clean(ax, "x")
        topics = " and ".join(d["topic"] for d in family["domains"])
        add(
            f,
            "case_" + family["id"],
            topics[0].upper() + topics[1:],
            "Prospectively assigned case " + family["id"],
            "The family and source words were assigned before acquisition. Each destination has the greatest mean absolute probability across the two wordings and both orders for that architecture. Open points mark AB, filled points BA. Teal is the first wording and rust the second. The companion table gives every probability and the mass of the entire response panel."
            + (
                " Some factual digits were supplied after a noncanonical natural response; the ledger identifies their cells."
                if any(not all(z["natural_anchor"]) for z in group)
                else ""
            ),
        )
    f, axes = grid(3, 4.45)
    for ax, z in zip(axes[0], [r for r in cases if r["selection"].startswith("post hoc")]):
        for j, name in enumerate(("Writer 1", "Writer 2")):
            a, b = [100 * x for x in z["cells"][2 * j : 2 * j + 2]]
            ax.plot([0, 1], [a, b], "o-", color=(TEAL, CLAY)[j], label=name, lw=2)
        ax.set(
            xticks=[0, 1],
            xticklabels=["AB", "BA"],
            xlim=(-0.25, 1.25),
            ylim=(-3, 103),
            yticks=(0, 25, 50, 75, 100),
            ylabel="Absolute probability (%)",
            title=z["cue"] + " → " + z["target"] + "\n" + LABEL[z["model"]] + " · " + z["family"],
        )
        ax.legend(fontsize=8)
        clean(ax)
    add(
        f,
        "case_extremes",
        "Concordant, contradictory and negligible edge changes",
        "Post hoc selection",
        "Left to right, the largest weaker-of-two change among concordant edges, the corresponding largest discordant change, and the smallest larger-of-two change. All candidates had mean probability at least 5% across four cells. All three panels use the same 0–100% probability scale. Their companion table gives all four probabilities to five decimal places. These are selected extremes.",
    )
