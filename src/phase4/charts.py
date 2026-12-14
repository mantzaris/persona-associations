"""Family-level comparisons and time courses. Return captions with the quantities pictured."""

from .drawing import *
from .cohort import Family
from .design import PRIMARY, LAGS
from .statistics import h2, stat
from .study import MODELS


def number(s):
    return float(s)


def run(result, secondary, cal):
    cards = []

    def add(name, title, section, caption, f):
        save(f, name)
        cards.append(dict(file=name, title=title, section=section, caption=caption))

    rows = read_rows(OUT / "family_estimates.csv")
    by = {m: [r for r in rows if r["model"] == m and r["eligible"] == "True"] for m in MODELS}
    f, axes = grid()
    limit = (
        max(float(r[k]) * 100 for rr in by.values() for r in rr for k in ("block_tv", "control_tv"))
        * 1.08
    )
    for ax, m in zip(axes[0], MODELS):
        x = [100 * float(r["control_tv"]) for r in by[m]]
        y = [100 * float(r["block_tv"]) for r in by[m]]
        ax.plot([0, limit], [0, limit], c=GREY, lw=1)
        ax.scatter(x, y, c=MODEL_COL[m], s=34, alpha=0.75, edgecolors="white", linewidths=0.55)
        pad = 100 * (result[m]["allowance"] + 0.002)
        ax.plot([0, limit], [pad, limit + pad], c=CLAY, lw=1, ls="--")
        ax.set(
            xlim=(-limit * 0.025, limit),
            ylim=(-limit * 0.025, limit),
            aspect="equal",
            xlabel="Within-topic reordering (pp)",
            title=LABEL[m],
        )
        clean(ax)
    axes[0, 0].set_ylabel("Cross-topic block swap (pp)")
    add(
        "matched_orders",
        "Does exchanging topic blocks exceed generic reordering?",
        "Confirmatory comparison",
        "Each dot is one eligible topic family, averaged over two wordings and six cues. Both permutations move the same four earlier turns by two slots. The solid diagonal is equality. The dashed line adds the prespecified 0.2 percentage points and the architecture’s calibrated allowance. Eight neutral turns and the factual answer follow both permutations.",
        f,
    )
    f, axes = grid(1, 4.8, 12)
    ax = axes[0, 0]
    for m, shift in zip(MODELS, (-0.18, 0, 0.18)):
        yy = [100 * float(r["excess"]) for r in by[m]]
        xx = [int(r["family"][1:]) - 9 + shift for r in by[m]]
        ax.scatter(xx, yy, s=26, c=MODEL_COL[m], label=LABEL[m], alpha=0.82)
    ax.axhline(0, color=INK, lw=1)
    ax.axhline(0.2, color=CLAY, lw=0.9, ls="--")
    ax.set(
        xlabel="Held-out topic family (assigned order)",
        ylabel="Block distance minus matched control (pp)",
        xticks=[1, 4, 8, 12, 16, 20, 24, 28, 32],
    )
    ax.legend(ncol=3)
    clean(ax)
    add(
        "family_order_excess",
        "How much does the excess vary between topics?",
        "Family variation",
        "Positive differences favor the cross-topic swap. The dashed line is the common practical minimum before numerical adjustment. Qwen and Phi share the 32 assigned families; NeMo has the first eight. Each family contributes equally.",
        f,
    )
    f, axes = grid()
    methods = [
        ("matching_margin", "Named edges"),
        ("community_margin", "Groups"),
        ("spectral_margin", "Spectrum"),
        ("text_bag_margin", "Word counts"),
        ("text_recent_margin", "Recent 4 turns"),
        ("text_sem_decay_margin", "Decayed semantics"),
        ("text_full_margin", "Whole-text encoder"),
    ]
    for ax, m in zip(axes[0], MODELS):
        y = list(range(len(methods)))
        for j, (k, name) in enumerate(methods):
            vals = tensor([float(r[k]) for r in by[m]])
            hits = (vals > 1e-14).double() + 0.5 * (vals.abs() <= 1e-14).double()
            s = stat(hits)
            interval(ax, j, s, MODEL_COL[m], 100, True)
        ax.axvline(50, color=GREY, ls="--", lw=0.9)
        ax.set(
            yticks=y,
            yticklabels=[n for _, n in methods],
            xlim=(-2, 103),
            xlabel="Correct order matches (%)",
            title=LABEL[m],
        )
        ax.invert_yaxis()
        clean(ax, "x")
    add(
        "rewrite_matching",
        "Can a second writer’s ordering be recognized?",
        "Independent wording",
        "Each comparison pairs an AB and a BA network from each writer. Lower same-order matching cost counts as correct and a tie counts one half. The preregistered distance uses squared Hellinger distance with an explicit residual. Grouped probabilities, singular spectra and text-only controls have their own scales. Intervals resample families.",
        f,
    )
    f, axes = grid()
    for ax, m in zip(axes[0], MODELS):
        g = Family(m, families("evaluation", m)[0])
        z = (
            torch.stack([torch.stack([h2(g.get(a, 0), g.get(b, 1)) for b in PRIMARY]) for a in PRIMARY])
            * 1000
        )
        obj = ax.imshow(z.tolist(), cmap="YlGnBu", vmin=0, aspect="equal")
        lo, hi = obj.get_clim()
        for i in range(4):
            for j in range(4):
                ax.text(
                    j,
                    i,
                    f"{float(z[i, j]):.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if float(z[i, j]) > 0.58 * hi else INK,
                )
        labs = ["AB", "BA", "Alt 1", "Alt 2"]
        ax.set(
            xticks=range(4),
            xticklabels=labs,
            yticks=range(4),
            yticklabels=labs,
            xlabel="Second writer",
            title=LABEL[m],
        )
    axes[0, 0].set_ylabel("First writer")
    add(
        "rewrite_heatmap",
        "The four orderings in one new family",
        "Cross-wording distances",
        "Cells are squared Hellinger distances multiplied by 1,000 for the Recife weather and photo-archive family. Darker shades indicate larger distances within each architecture; cell labels give the common numerical unit. The upper-left two-by-two block enters the primary matching calculation.",
        f,
    )
    f, axes = grid(2, 4.5)
    for j, m in enumerate(MODELS):
        S = result[m]["metrics"]
        xx = j
        axes[0, 0].plot(
            [xx, xx],
            [100 * S["block_prefix_tv"]["mean"], 100 * S["block_upper"]["mean"]],
            lw=5,
            c=MODEL_COL[m],
            alpha=0.32,
        )
        for k, marker, shift in (
            ("block_tv", "o", -0.07),
            ("block_prefix_tv", "D", 0),
            ("block_upper", "s", 0.07),
        ):
            axes[0, 0].scatter(
                xx + shift, S[k]["mean"] * 100, s=52, marker=marker, c=MODEL_COL[m], zorder=3
            )
        for k, shift, marker in (
            ("block_R", -0.12, "o"),
            ("block_tv", 0, "s"),
            ("block_prefix_tv", 0.12, "D"),
        ):
            axes[0, 1].scatter(
                xx + shift,
                S[k]["mean"] * 100,
                s=65,
                marker=marker,
                c=MODEL_COL[m],
                label={
                    "block_R": "Named redistribution R",
                    "block_tv": "Named + one residual",
                    "block_prefix_tv": "Named + 32 residual regions",
                }[k]
                if j == 0
                else None,
            )
    for ax in axes[0]:
        ax.set(
            xticks=range(3),
            xticklabels=[LABEL[m] for m in MODELS],
            xlim=(-0.55, 2.55),
            ylabel="Probability (percentage points)",
        )
        clean(ax)
    axes[0, 0].set_title("Attainable range of full TV")
    axes[0, 1].set_title("Observed lower-bound components")
    axes[0, 1].legend(fontsize=8)
    add(
        "missing_mass",
        "What can unmeasured responses still change?",
        "Incomplete probability",
        "In the left panel circles show the ordinary lower bound, diamonds the refined lower bound, and squares the attainable upper bound. The right panel magnifies named redistribution and the lower bounds. Native first-token partitions retain changes that cancel inside one tail bin. Surface formatting can also contribute to their separation.",
        f,
    )
    f, axes = grid()
    covers = read(OUT / "adaptive_coverage.json")
    for ax, m in zip(axes[0], MODELS):
        rr = [r for r in covers if r["model"] == m]
        for r in rr:
            pts = r["budgets"]
            ax.plot([k for k, v in pts], [100 * v for k, v in pts], lw=0.8, c=MODEL_COL[m], alpha=0.30)
            ax.scatter([pts[-1][0]], [100 * pts[-1][1]], s=11, c=MODEL_COL[m], alpha=0.6)
            if "full_mass" in r:
                ax.scatter(1614, 100 * r["full_mass"], marker="D", s=22, c=CLAY, alpha=0.65)
        ax.axhline(80, c=GREY, ls="--", lw=1)
        ax.set(
            xscale="log",
            xlim=(3, 2200),
            ylim=(-2, 102),
            xlabel="Named terms scored",
            title=LABEL[m],
            xticks=[4, 16, 64, 128, 1614],
            xticklabels=["4", "16", "64", "128", "1,614"],
        )
        clean(ax)
    axes[0, 0].set_ylabel("Captured probability (%)")
    add(
        "adaptive_coverage",
        "Spending more scoring effort where mass is missing",
        "Probability coverage",
        "Each teal, rust or blue trace represents one cue and history. Scoring starts with the fixed development panel and stops above 80% coverage or after 128 terms. Diamonds independently score the original 1,614-word dictionary exhaustively for key and chef. Expanded and original menus need not contain precisely the same spellings.",
        f,
    )
    f, axes = grid()
    samples = read_rows(OUT / "sampling_families.csv")
    for ax, m in zip(axes[0], MODELS):
        rr = [z for z in samples if z["model"] == m]
        x = [100 * float(z["panel_pred"]) for z in rr]
        y = [100 * float(z["panel_hit"]) for z in rr]
        ax.plot([0, 100], [0, 100], c=GREY, lw=0.9)
        ax.scatter(
            x,
            y,
            s=48,
            facecolors=[
                MODEL_COL[m] if int(z["natural_draws"]) == int(z["draws"]) else "white" for z in rr
            ],
            edgecolors=MODEL_COL[m],
        )
        ax.set(
            xlim=(0, 100),
            ylim=(0, 100),
            aspect="equal",
            title=LABEL[m],
            xlabel="Predicted captured mass (%)",
        )
        clean(ax)
    axes[0, 0].set_ylabel("Unrestricted draws in exact panel (%)")
    add(
        "unrestricted_check",
        "Do independent draws land in the measured events?",
        "Response sampling",
        "Each dot pools 192 fresh temperature-one draws within one held-out family, across six cues, two wordings and two block orders. An open point includes some supplied factual digits. A hit must have a registered native surface and terminator. The diagonal shows exact agreement; binomial sampling variation remains even for a fixed model law.",
        f,
    )
    f, axes = grid(2, 4.7)
    for m in MODELS:
        lag = result[m]["lag"]
        x = list(range(len(LAGS)))
        y = [100 * lag[str(t)]["mean"] for t in LAGS]
        axes[0, 0].plot(x, y, "o-", c=MODEL_COL[m], lw=1.5, ms=4, label=LABEL[m])
        axes[0, 0].fill_between(
            x,
            [100 * lag[str(t)]["lo"] for t in LAGS],
            [100 * lag[str(t)]["hi"] for t in LAGS],
            color=MODEL_COL[m],
            alpha=0.10,
        )
    axes[0, 0].set(
        xticks=range(8),
        xticklabels=LAGS,
        xlabel="Identical intervening exchanges",
        ylabel="Absolute lower bound on TV (pp)",
        title="Visible history remains in context",
    )
    axes[0, 0].legend(fontsize=8)
    clean(axes[0, 0])
    tim = read_rows(OUT / "temporal_estimates.csv")
    for m in MODELS:
        z = [r for r in tim if r["model"] == m]
        for l in LAGS:
            sub = [r for r in z if int(r["lag"]) == l and r["exact"] == "True"]
            if sub:
                axes[0, 1].scatter(
                    [float(tensor([int(r["neutral_tokens"]) for r in sub]).mean())],
                    [100 * float(tensor([float(r["tv"]) for r in sub]).mean())],
                    color=MODEL_COL[m],
                    s=23,
                )
    axes[0, 1].set(
        xlabel="Mean native intervening tokens",
        ylabel="Absolute lower bound on TV (pp)",
        title="The same checkpoints on a token scale",
    )
    clean(axes[0, 1])
    add(
        "decay_paths",
        "What survives a longer common suffix?",
        "Temporal persistence",
        "Every point compares reordered earlier text after the same final topical exchange and the same factual answer. The left panel gives family means and 95% whole-family bootstrap intervals. The right panel uses the actual native tokens consumed by the neutral turns. Clock time, exchange count and token distance are distinct quantities.",
        f,
    )
    f, axes = grid()
    labs = [
        ("shortAB", "Half exposure"),
        ("repeatAB", "Double exposure"),
        ("cycleAB", "Return cycle"),
        ("long", "Longer neutral"),
        ("related", "Topical suffix"),
    ]
    for ax, m in zip(axes[0], MODELS):
        for j, (k, _) in enumerate(labs):
            interval(ax, j, secondary[m]["temporal_minus_standard"][k], MODEL_COL[m], 100, True)
        ax.axvline(0, c=GREY, lw=1)
        ax.set(
            yticks=range(5),
            yticklabels=[t for _, t in labs],
            xlabel="Change from ordinary eight-turn suffix (pp)",
            title=LABEL[m],
        )
        ax.invert_yaxis()
        clean(ax, "x")
    add(
        "exposure_controls",
        "Changing exposure, recurrence and intervening content",
        "Temporal controls",
        "Rows show paired family differences in the unsigned TV lower bound. Half and double exposure change the number of earlier interior exchanges. The return cycle revisits an earlier topic. Longer neutral wording changes token distance; the topical suffix replaces neutral content with identical repeated topical turns in both arms.",
        f,
    )
    f, axes = grid()
    for ax, m in zip(axes[0], MODELS):
        s = result[m]["forecasts"]
        source = "phi" if m == "qwen" else "qwen"
        for j, (fit, k) in enumerate(
            [
                (m, "persistence_gain"),
                (m, "schedule_gain"),
                (source, "persistence_gain"),
                (source, "schedule_gain"),
            ]
        ):
            interval(ax, j, s[fit][k], MODEL_COL[m] if j < 2 else GREY, 10000, True)
        ax.axvline(0, c=INK, lw=0.8)
        ax.set(
            yticks=range(4),
            yticklabels=[
                "Own vs persistence",
                "Own vs schedule",
                "Transfer vs persistence",
                "Transfer vs schedule",
            ],
            xlabel="MSE reduction (×10,000)",
            title=LABEL[m],
        )
        ax.invert_yaxis()
        clean(ax, "x")
    add(
        "forecast_gain",
        "Does a measured checkpoint improve prediction?",
        "Forecasting",
        "Positive paired reductions favor the selected checkpoint-updated predictor. Selection used validation families before evaluation. The target is the full signed change in square-root probabilities, including each cue’s residual. Transferred fits use the other primary model for Qwen and Qwen for Phi and NeMo.",
        f,
    )
    f, axes = grid(3, 5.6, rows=2)
    import csv, gzip

    with gzip.open(OUT / "forecast_coordinates.csv.gz", "rt") as stream:
        coords = list(csv.DictReader(stream))
    for j, m in enumerate(MODELS):
        family = next(v["family"] for v in coords if v["model"] == m)
        for k in (1, 2):
            sub = [
                r
                for r in coords
                if r["model"] == m and r["family"] == family and int(r["component"]) == k
            ]
            ax = axes[k - 1, j]
            for name, col, style in (
                ("observed", INK, "-"),
                ("schedule", CLAY, "--"),
                ("checkpoint", TEAL, ":"),
            ):
                ax.plot(
                    range(len(sub)),
                    [float(a[name]) for a in sub],
                    style,
                    marker=".",
                    ms=4,
                    color=col,
                    lw=1.4,
                    label=name,
                )
            ax.set(xticks=range(len(sub)), xticklabels=[r["lag"] for r in sub])
            clean(ax)
            if k == 1:
                ax.set_title(LABEL[m])
            else:
                ax.set_xlabel("Identical turns")
            if j == 0:
                ax.set_ylabel(f"Component {k}")
    axes[0, 0].legend(fontsize=8)
    add(
        "trajectory_coordinates",
        "Two coordinates of an independently measured path",
        "Forecast trajectories",
        "Coordinates are projected onto each model’s development basis with its original sign. The same held-out family is shown across models. Schedule forecasts only use known text and timing; checkpoint forecasts can use the previous observation. Transfer scores and the fraction of held-out energy retained are reported separately.",
        f,
    )
    f, axes = grid(2, 4.3)
    for j, m in enumerate(MODELS):
        for kind, style in (("answer", "--"), ("probe", "-")):
            for ax, metric in zip(axes[0], ("rms", "RSA")):
                y = [result[m]["metrics"][f"{kind}_layer{i}_{metric}"]["mean"] for i in (1, 2, 3, 4)]
                ax.plot(
                    range(1, 5),
                    y,
                    style,
                    marker="o",
                    ms=3,
                    color=MODEL_COL[m],
                    label=LABEL[m] + " " + kind,
                )
    for ax in axes[0]:
        ax.set(
            xticks=range(1, 5),
            xticklabels=["¼", "½", "¾", "last"],
            xlabel="Fraction of transformer depth",
        )
        clean(ax)
    axes[0, 0].set(
        ylabel="Projected hidden displacement (RMS)", title="At identical factual and probe tokens"
    )
    axes[0, 1].set(
        ylabel="Within-family RSA correlation", title="Correspondence with network differences"
    )
    axes[0, 1].legend(fontsize=7.5, ncol=2)
    add(
        "layer_displacement",
        "Where do identical later tokens diverge?",
        "Representations",
        "Early, middle and late residual states were projected into 32 fixed coordinates, with equal within-model scales. Dashed lines show the factual answer. Solid lines show the association probe. RSA correlates six between-arm distances for each independent wording and then averages within topic.",
        f,
    )
    f, axes = grid(2, 4.35)
    for j, m in enumerate(MODELS):
        z = cal[m]["precision"]
        p = z.get("BF16_relative_to_FP32")
        axes[0, 0].scatter(j - 0.13, z["per_edge_max"] * 100, marker="s", s=44, color=MODEL_COL[m])
        axes[0, 0].scatter(j + 0.13, z["allowance"] * 100, marker="D", s=44, color=MODEL_COL[m])
        if p:
            axes[0, 1].plot(
                [0, 1],
                [100 * p["blocked_TV_BF16"], 100 * p["blocked_TV_FP32"]],
                "o-",
                color=MODEL_COL[m],
                label=LABEL[m],
            )
    axes[0, 0].set(
        xticks=range(3),
        xticklabels=[LABEL[m] for m in MODELS],
        yscale="log",
        ylabel="Probability (pp, log scale)",
        title="Observed edge error and conservative TV allowance",
    )
    axes[0, 1].set(
        xticks=[0, 1],
        xticklabels=["BF16", "FP32"],
        xlim=(-0.25, 1.25),
        ylabel="Mean development blocked TV (pp)",
        title="Same histories, same complete events",
    )
    axes[0, 1].legend()
    clean(axes[0, 0])
    clean(axes[0, 1])
    add(
        "numerical_precision",
        "How much does arithmetic change the result?",
        "Numerical reliability",
        "Squares mark the largest observed per-edge difference across checked scoring methods. Diamonds give the more conservative family-contrast allowance used by H1. Independent direct teacher forcing checks a sparse set of native paths. The right panel remeasures the same development histories at both precisions; NeMo fits in BF16 only.",
        f,
    )
    return cards
