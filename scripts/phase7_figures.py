"""Vector scientific figures. Inputs are GPU-computed sufficient statistics and measured arrays."""

import json
import os
import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib import patches, colors
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/ada_associations_v7"
FIG = ROOT / "figures/phase7"
FIG.mkdir(parents=True, exist_ok=True)
os.environ["SOURCE_DATE_EPOCH"] = "1797292800"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.labelsize": 9,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#A8B5BA",
        "text.color": "#203840",
        "axes.labelcolor": "#2C454B",
        "xtick.color": "#455F66",
        "ytick.color": "#455F66",
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "svg.hashsalt": "persona-phase-seven",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "lines.linewidth": 1.75,
        "savefig.facecolor": "white",
    }
)
Q = "#167889"
P = "#BC5C38"
DARK = "#233B45"
GREY = "#65787D"
GOLD = "#AB832D"
PUR = "#855D91"
GREEN = "#50805E"
PALETTE = [Q, P, GREEN, PUR, GOLD, "#5A7DAC", "#A84F68", "#737946"]
MOD = ("qwen", "phi")
N = {"qwen": "Qwen", "phi": "Phi"}
MC = {"qwen": Q, "phi": P}
div = colors.LinearSegmentedColormap.from_list(
    "signed", [P, "#F8E8D8", "#FAFBF8", "#C1E0DE", Q]
)
sequential = colors.LinearSegmentedColormap.from_list(
    "mass", ["#FCFCF7", "#D3E7DC", "#72B5AC", "#277987", "#163D59"]
)
WORDS = json.loads((OUT / "instrument.json").read_text())["cues"]
records = {}


def read(path):
    return json.loads((OUT / (path + ".json")).read_text())


def figaxes(n=2, rows=1, w=8.8, h=4.2):
    f, ar = plt.subplots(rows, n, figsize=(w, h), squeeze=False, layout="constrained")
    return f, ar.flatten()


def clean(ax, y=True):
    ax.set_axisbelow(True)
    ax.grid(axis="y" if y else "x", color="#DCE4E3", lw=0.6)


def chance(ax):
    ax.axhline(0.5, color=GREY, lw=0.9, ls="--", zorder=1.8)


def save(f, name):
    f.savefig(
        FIG / (name + ".pdf"),
        metadata={
            "Title": name.replace("_", " "),
            "Author": "Persona Associations research project",
            "Creator": "Matplotlib",
        },
    )
    f.savefig(
        FIG / (name + ".svg"),
        metadata={
            "Title": name.replace("_", " "),
            "Creator": "Persona Associations research project",
            "Date": "2026-12-15",
        },
    )
    svg = FIG / (name + ".svg")
    svg.write_text("\n".join(line.rstrip(" \t") for line in svg.read_text().splitlines()) + "\n")
    plt.close(f)


def curve(ax, x, y, tag, **kw):
    obj = ax.plot(x, y, **kw)[0]
    obj.set_gid(tag)
    records[tag] = dict(x=list(map(float, x)), y=list(map(float, y)))
    return obj


def interval(ax, x, v, color, label=None, tag=None):
    y = v["mean"]
    container = ax.errorbar(
        x,
        y,
        yerr=[[max(0, y - v["lo"])], [max(0, v["hi"] - y)]],
        color=color,
        fmt="o",
        ms=6,
        capsize=3,
        label=label,
        zorder=3,
    )
    if tag:
        container.lines[0].set_gid(tag + "-point")
        container.lines[2][0].set_gid(tag + "-interval")
        records[tag] = dict(category_position=x, mean=y, lo=v["lo"], hi=v["hi"])


def legend(ax, **kw):
    ax.legend(frameon=False, fontsize=8, handlelength=2.0, labelspacing=0.45, **kw)


def common_range(axes, direction):
    limits = [ax.get_xlim() if direction == "x" else ax.get_ylim() for ax in axes]
    extent = (min(v[0] for v in limits), max(v[1] for v in limits))
    for ax in axes:
        if direction == "x":
            ax.set_xlim(*extent)
        else:
            ax.set_ylim(*extent)


def top(ax, t):
    ax.set_title(t, loc="left", pad=10)


def heatbar(f, img, axes, signed, units=None, **options):
    cb = f.colorbar(img, ax=axes, extend="both" if signed else "neither", **options)
    cb.ax.tick_params(labelsize=7)
    if signed:
        limit = float(img.norm.vmax)
        ticks = [q * limit for q in (-1, -.1, -.01, 0, .01, .1, 1)]
        labels = [format(v, ".2g").replace("-", "−") if v else "0" for v in ticks]
        cb.set_ticks(ticks, labels=labels)
        cb.minorticks_off()
    if cb.solids is not None:
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor("face")
    if units:
        cb.set_label(units, fontsize=8)


def gridheat(f, ax, arr, title, signed=False, limit=None, units=None, labels=None, colorbar=True):
    if signed:
        extent = limit or max(float(np.abs(arr).max()), 1e-12)
        norm = colors.SymLogNorm(max(extent / 120, 1e-10), vmin=-extent, vmax=extent)
        cmap = div
    else:
        norm = colors.LogNorm(vmin=1e-6, vmax=limit or 1.0)
        cmap = sequential
    rows, cols = arr.shape
    img = ax.pcolormesh(
        np.arange(cols + 1) - 0.5,
        np.arange(rows + 1) - 0.5,
        arr,
        cmap=cmap,
        norm=norm,
        shading="flat",
        linewidth=0,
        antialiased=False,
    )
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)
    top(ax, title)
    if labels:
        ax.set_xticks(range(len(labels[1])), labels[1], rotation=80, fontsize=6.4)
        ax.set_yticks(range(len(labels[0])), labels[0], fontsize=6.4)
    else:
        ax.set_xlabel("Response word")
        ax.set_ylabel("Cue word")
    if colorbar:
        heatbar(f, img, ax, signed, units, fraction=0.048, pad=0.025)
    return img


def audit():
    d = read("phase6_audit")
    f, axs = figaxes(h=3.6)
    for ax, m in zip(axs, MOD):
        methods = ("out", "null_out", "label_out")
        for j, (c, la, col) in enumerate(
            (("original_frozen", "Frozen", GREY), ("unit", "Unit scale", MC[m]))
        ):
            a = [
                next(
                    r["accuracy"]
                    for r in d["rows"]
                    if r["model"] == m and r["method"] == mtd and r["calibration"] == c
                )
                for mtd in methods
            ]
            xx = np.arange(3) + (j - 0.5) * 0.16
            if c == "original_frozen" and m == "qwen":
                curve(
                    ax,
                    xx[:1],
                    a[:1],
                    "audit-" + m + "-" + c,
                    marker="o",
                    color=col,
                    ls="none",
                    label=la,
                    ms=7,
                )
                curve(
                    ax,
                    xx[1:],
                    a[1:],
                    "audit-zero-qwen",
                    marker="X",
                    color=DARK,
                    ls="none",
                    label="Zero scale · 158 ties",
                    ms=7,
                )
            else:
                curve(
                    ax,
                    xx,
                    a,
                    "audit-" + m + "-" + c,
                    marker="o",
                    color=col,
                    ls="none",
                    label=la,
                    ms=7,
                )
        raw = d["models"][m]["separate_draws_unit"]["individual_accuracy"]
        ax.scatter(
            np.linspace(0.96, 1.04, len(raw)),
            raw,
            s=9,
            color=GOLD,
            alpha=0.65,
            label="24 individual nulls",
        )
        chance(ax)
        clean(ax)
        top(ax, N[m])
        ax.set_ylim(0.32, 0.86)
        ax.set_xlim(-0.5, 2.5)
        ax.set_xticks(range(3), ["One hop", "Strength null", "Label shuffle"])
        ax.set_ylabel("Unconditional recovery")
        legend(ax, loc="upper left")
    save(f, "audit_positive_scale")


def structure():
    raw = {m: np.load(OUT / "structure" / (m + ".npz")) for m in MOD}
    summ = read("structure")["models"]
    f, axs = figaxes(3, h=3.45, w=10)
    for m in MOD:
        d = raw[m]
        c = MC[m]
        for ax, k, tag, n in (
            (axs[0], "conditional_concentration", "weight", 12),
            (axs[1], "order_sqrt_edges", "edges", 128),
            (axs[2], "order_sqrt_singular_modes", "modes", 40),
        ):
            ys = d[k][:n]
            curve(
                ax,
                np.arange(1, len(ys) + 1),
                ys,
                "sparse-" + m + "-" + tag,
                color=c,
                label=N[m],
            )
        for ax in axs:
            ax.set_ylim(0, 1.035)
    for ax, t, x, y in zip(
        axs,
        ["Named response mass", "Order-change energy", "Singular-mode energy"],
        ["Strongest responses per cue", "Strongest directed edges", "Leading modes"],
        [
            "Cumulative named probability",
            "Cumulative squared change",
            "Cumulative squared change",
        ],
    ):
        top(ax, t)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        clean(ax)
    legend(axs[1], loc="lower right")
    save(f, "B_concentration")
    f, axs = figaxes(2, h=3.7)
    for m in MOD:
        d = raw[m]
        ax = axs[0]
        p = [0, 0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999, 1.0]
        curve(
            ax,
            p,
            d["weight_quantiles"],
            "quantiles-" + m,
            color=MC[m],
            marker=".",
            label=N[m],
        )
        ax = axs[1]
        ax.scatter(
            d["row_coverage"],
            d["neff"],
            marker="o" if m == "qwen" else "^",
            s=18,
            alpha=0.65,
            color=MC[m],
            label=N[m],
        )
    top(axs[0], "Distribution of directed weights")
    axs[0].set_yscale("log")
    axs[0].set_ylim(top=1.03)
    axs[0].set_xlabel("Quantile across measured cells")
    axs[0].set_ylabel("Absolute probability")
    top(axs[1], "Coverage and local concentration")
    axs[1].set_xlabel("Captured probability per cue")
    axs[1].set_ylabel("Effective neighbors   1 / ∑q²")
    for ax in axs:
        clean(ax)
        legend(ax)
    save(f, "B_probabilities_coverage")
    f, axs = figaxes(2, h=3.7)
    for ax, m in zip(axs, MOD):
        s = summ[m]["concentration"]
        for k, lab, c in (
            ("order_sqrt", "All order changes", MC[m]),
            ("above_precision", "Above numeric floor", GREY),
            ("positive_rewrite_product", "Same-sign product", GREEN),
            ("reversal_magnitude", "Opposite-sign product", PUR),
        ):
            vals = [v["mean"] for v in s[k]["edges"]]
            curve(
                ax,
                [50, 75, 90, 95],
                vals,
                "energy-" + m + "-" + k,
                marker="o",
                color=c,
                label=lab,
            )
        top(ax, N[m])
        ax.set_xlabel("Percent of energy")
        ax.set_ylabel("Directed edges required")
        ax.set_yscale("log")
        clean(ax)
    legend(axs[1])
    save(f, "B_rewrite_energy")


def populations():
    d = read("population")
    f, axs = figaxes(2, h=3.65)
    for ax, m in zip(axs, MOD):
        for name, lab, col in (
            ("co_dc", "Directed co-block", Q),
            ("co_uniform", "Uniform propensity", GOLD),
            ("tied_dc", "Tied roles", P),
            ("mixed", "Mixed membership", PUR),
            ("spectral", "Directed spectral", GREEN),
            ("nested", "Hierarchy", GREY),
        ):
            rows = [v for v in d["grid"] if v["model"] == m and v["method"] == name]
            curve(
                ax,
                [v["k"] for v in rows],
                [v["validation_h2"] for v in rows],
                "recon-" + m + "-" + name,
                label=lab,
                color=col,
                marker=".",
                ls="--" if name in ("co_uniform", "nested") else "-",
            )
        top(ax, N[m])
        ax.set_xlabel("Populations per role")
        ax.set_ylabel("Held-history squared Hellinger loss")
        ax.set_xticks([2, 4, 8, 12, 16])
        clean(ax)
    legend(axs[1], loc="upper right")
    save(f, "C_population_fit")
    f, axs = figaxes(2, h=3.7)
    for ax, m in zip(axs, MOD):
        vals = d["models"][m]["neutral_stability"]
        for j, name in enumerate(("source", "destination")):
            for pos, k in enumerate(("4", "8", "16")):
                yy = vals[k][name]
                ax.scatter(
                    pos + (j - 0.5) * 0.30 + np.linspace(-0.055, 0.055, len(yy)),
                    yy,
                    marker="o" if j == 0 else "^",
                    color=(Q if j == 0 else P),
                    s=22,
                    label=name.title() if pos == 0 else None,
                )
        top(ax, N[m])
        ax.set_ylim(-0.1, 1.05)
        ax.set_xticks(range(3), ["4", "8", "16"])
        ax.set_xlabel("Directed co-block populations")
        ax.set_ylabel("Adjusted Rand across neutral pairs")
        clean(ax)
        legend(ax, loc="lower left")
    save(f, "C_role_stability")


def mechanisms(stage):
    d = read("mechanisms_" + stage)["models"]
    f, axs = figaxes(2, h=3.8)
    for ax, m in zip(axs, MOD):
        v = [r for r in d[m]["rows"] if r["k"] == 8 and r["mechanism"] != "neutral"]
        for i, r in enumerate(v):
            interval(ax, i, r["cos"], PALETTE[i])
        ax.set_xticks(
            range(6),
            [
                "Block\ninteractions",
                "Role\nchanges",
                "Both",
                "Mass and\npropensity",
                "PCA",
                "All",
            ],
        )
        ax.tick_params(axis="x", labelsize=7)
        ax.axhline(0, color=GREY, ls="--", lw=1)
        top(ax, N[m])
        ax.set_ylabel("Mean cross-rewrite directional cosine")
        clean(ax)
    common_range(axs, "y")
    save(f, "D_change_models_" + stage)
    f, axs = figaxes(2, h=3.95)
    labels = [
        "Cue mass",
        "Cue roles",
        "Response roles",
        "Block interactions",
        "Response propensity",
        "Edge residual",
    ]
    for ax, m in zip(axs, MOD):
        v = d[m]["allocation"]["factors"]
        for i, r in enumerate(v.values()):
            z = r["covariance"]
            mean = z["mean"]
            ax.errorbar(
                mean,
                5 - i,
                xerr=[[mean - z["lo"]], [z["hi"] - mean]],
                fmt="o",
                capsize=3,
                color=PALETTE[i],
            )
        ax.axvline(0, color=GREY, ls="--", lw=1)
        ax.set_yticks(range(6), labels[::-1])
        top(ax, N[m])
        ax.set_xlabel("Cross-rewrite inner-product contribution")
        clean(ax, False)
    common_range(axs, "x")
    save(f, "D_decomposition_" + stage)


def compression(stage):
    vals = read("compression_" + stage)["rows"]
    for lane, tag in (
        ("same_cues", "same"),
        ("disjoint_cues_shared_responses", "disjoint_cues"),
    ):
        f, axs = figaxes(2, h=4.0)
        for ax, m in zip(axs, MOD):
            r = [x for x in vals if x["model"] == m and x["lane"] == lane]
            colorspec = [
                ("co_dc", "Co-block", Q),
                ("mixed", "Mixed roles", PUR),
                ("pca", "PCA", P),
                ("nmf", "NMF", GREEN),
                ("random_projection", "Random projection", GREY),
                ("semantic", "Semantic groups", GOLD),
            ]
            for name, label, c in colorspec:
                rows = [v for v in r if v["method"] == name]
                curve(
                    ax,
                    [v["k"] ** 2 for v in rows],
                    [v["accuracy"] for v in rows],
                    "codec-" + stage + tag + m + name,
                    color=c,
                    label=label,
                    marker=".",
                    ls="--" if name == "random_projection" else "-",
                )
            full = next(v for v in r if v["method"] == "full_sqrt")
            ax.axhline(
                full["accuracy"], color=DARK, lw=1.2, ls=":", label="Full square"
            )
            chance(ax)
            ax.set_xscale("log", base=2)
            ax.set_xticks([4, 16, 64, 256], [4, 16, 64, 256])
            ax.set_ylim(0.35, 1.01)
            top(ax, N[m])
            clean(ax)
            ax.set_xlabel("Nominal coordinates per measured history")
            ax.set_ylabel("Cross-rewrite order recovery")
        axs[1].legend(frameon=False, fontsize=6.6, ncol=2, loc="lower right")
        save(f, "E_compression_" + tag + "_" + stage)
    f, axs = figaxes(2, h=3.7)
    for ax, m in zip(axs, MOD):
        for meth, lab, c in (
            ("co_dc", "Co-block", Q),
            ("mixed", "Mixed roles", PUR),
            ("pca", "PCA", P),
            ("random_projection", "Random projection", GREY),
            ("nmf", "NMF", GREEN),
        ):
            rr = [
                v
                for v in vals
                if v["model"] == m and v["method"] == meth and v["lane"] == "same_cues"
            ]
            curve(
                ax,
                [v["k"] ** 2 for v in rr],
                [v["decoder_bits"] for v in rr],
                "bits-" + stage + m + meth,
                label=lab,
                color=c,
                marker=".",
            )
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks([4, 16, 64, 256], [4, 16, 64, 256])
        top(ax, N[m])
        ax.set_xlabel("Nominal dynamic coordinates")
        ax.set_ylabel("Decoder lower bound, bits per family")
        clean(ax)
    legend(axs[1])
    common_range(axs, "y")
    save(f, "E_information_" + stage)


def primary():
    d = read("primary")["models"]
    f, axs = figaxes(2, h=3.7)
    for i, m in enumerate(MOD):
        a = d[m]["natural"]
        for j, key in enumerate(("population", "matched", "conventional")):
            v = a["methods"][key]
            for ax, metric in zip(axs, ("accuracy", "cos")):
                interval(
                    ax,
                    j + (i - 0.5) * 0.18,
                    v[metric],
                    MC[m],
                    f'{N[m]} ({a["n"]} families)' if j == 0 else None,
                    "registered-" + metric + "-" + m + "-" + key,
                )
    for ax, t, yl in zip(
        axs,
        ["Family order recovery", "Withheld directional agreement"],
        ["Unconditional accuracy", "Mean family cosine"],
    ):
        ax.set_xticks(range(3), ["Population", "Matched null", "Word ridge"])
        top(ax, t)
        ax.set_ylabel(yl)
        clean(ax)
    handles, labels = axs[0].get_legend_handles_labels()
    f.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False,
             fontsize=8, title="95% family-bootstrap intervals", title_fontsize=8)
    chance(axs[0])
    axs[0].set_ylim(0.45, 1.01)
    axs[1].axhline(0, color=GREY, ls="--", lw=0.8)
    save(f, "F_prospective_outcomes")
    sens = read("observer_sensitivities_fresh")
    f, axs = figaxes(2, h=3.9)
    fields = ("all", "demean", "nonself", "neutral_relative")
    for ax, m in zip(axs, MOD):
        for lab, c in (("population", Q), ("matched", GOLD), ("conventional", P)):
            k = read("observers")["models"][m]["choices"][lab]
            rows = [
                next(
                    r
                    for r in sens["rows"]
                    if r["model"] == m
                    and r["key"] == k
                    and r["scope"] == "all"
                    and r["representation"] == v
                )
                for v in fields
            ]
            curve(
                ax,
                range(4),
                [r["accuracy"]["mean"] for r in rows],
                "resid-" + m + lab,
                marker="o",
                label=lab,
                color=c,
            )
        ax.set_xticks(
            range(4),
            [
                "Full",
                "Row/column\ncentered",
                "Self-loops\nremoved",
                "Neutral\nrelative",
            ],
        )
        chance(ax)
        top(ax, N[m])
        ax.set_ylabel("Disjoint family recovery")
        ax.set_ylim(0.33, 1)
        clean(ax)
    legend(axs[1])
    save(f, "F_residual_controls")


def semantics():
    d = read("semantics")["models"]
    f, axs = figaxes(2, h=3.65)
    for ax, m in zip(axs, MOD):
        for j, side in enumerate(("source", "destination")):
            vals = d[m]["groups"]["co_dc_8"][side]["comparisons"]
            keys = ["thematic", "embedding", "wordnet", "phase6"]
            curve(
                ax,
                np.arange(4) + (j - 0.5) * 0.14,
                [vals[k]["ami"] for k in keys],
                "ami-" + m + side,
                color=(Q if j == 0 else P),
                ls="none",
                marker="o" if j == 0 else "^",
                label=side.title(),
                ms=7,
            )
        ax.set_xticks(
            range(4),
            [
                "Instrument\nthemes",
                "Independent\nembeddings",
                "WordNet\nnoun sense",
                "Phase 6\ncommunities",
            ],
        )
        top(ax, N[m])
        ax.set_ylabel("Adjusted mutual information")
        ax.axhline(0, color=GREY, ls="--", lw=0.8)
        clean(ax)
        legend(ax)
    common_range(axs, "y")
    save(f, "C_semantics_roles")
    f, axs = figaxes(2, h=3.65)
    for i, m in enumerate(MOD):
        h = d[m]["human"]
        for j, k in enumerate(("qap_unrestricted", "qap_within_group")):
            v = h[k]
            x = j + (i - 0.5) * 0.17
            axs[0].plot([x, x], v["null_ci"], lw=4, color=MC[m], alpha=0.35)
            axs[0].plot(
                x, v["observed"], "o", color=MC[m], label=N[m] if j == 0 else None
            )
        for j, k in enumerate(("cue_entropy", "incoming_frequency", "incoming_types")):
            v = h["swow"][k]
            x = j + (i - 0.5) * 0.17
            axs[1].plot([x, x], v["rank_boot_ci"], lw=2, color=MC[m])
            axs[1].plot(x, v["rho"], "o", color=MC[m])
    top(axs[0], "EAT directed edge ranks")
    axs[0].set_xticks([0, 1], ["All label swaps", "Within-theme swaps"])
    axs[0].set_ylabel("Spearman correlation")
    legend(axs[0])
    top(axs[1], "SWOW aggregate norm ranks")
    axs[1].set_xticks(
        range(3), ["Cue entropy", "Incoming\nfrequency", "Incoming\ntypes"]
    )
    axs[1].set_ylabel("Spearman correlation")
    for ax in axs:
        ax.axhline(0, color=GREY, ls="--", lw=0.9)
        clean(ax)
    save(f, "C_human_norms")
    theme_counts(d)


def theme_counts(models):
    labels = read("semantics")["instrument_themes"]
    observers = read("observers")["models"]
    for m in MOD:
        spec = observers[m]
        selected = spec["methods"][spec["choices"]["population"].split(".")[0]]["basis_key"]
        for fit in ("co_dc_8", selected, "mixed_16"):
            n = int(fit.rsplit("_", 1)[1])
            for side in ("source", "destination"):
                members = models[m]["groups"][fit][side]["members"]
                counts = np.zeros((len(labels), n), dtype=int)
                adjusted = np.ones_like(counts, dtype=float)
                for group in members:
                    counts[:, group["group"]] = group["counts_by_theme"]
                    adjusted[:, group["group"]] = group["bh_q_by_theme"]
                fig, axes = figaxes(1, w=8.2, h=2.55)
                ax = axes[0]
                ax.pcolormesh(np.arange(n+1)-.5, np.arange(9)-.5, counts,
                              cmap=sequential, vmin=0, vmax=8, linewidth=.4, edgecolors="white")
                ax.set_ylim(7.5, -.5)
                ax.set_xlim(-.5, n-.5)
                ax.set_yticks(range(8), labels)
                ax.set_xticks(range(n), range(1,n+1))
                ax.set_xlabel(("Cue" if side == "source" else "Response") + " role number")
                for j, i in zip(*np.nonzero(counts)):
                    val = str(counts[j, i]) + ("*" if adjusted[j, i] <= .05 else "")
                    ax.text(i, j, val, ha="center", va="center", fontsize=9,
                            color="white" if counts[j,i] >= 5 else DARK)
                for spine in ax.spines.values():
                    spine.set_visible(False)
                ax.tick_params(length=0)
                save(fig, "C_themes_" + m + "_" + fit + "_" + side)
