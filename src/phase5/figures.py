"""Publication-scale plates derived only from compact measurements and whole-family estimates."""

import csv
import gzip
import math
from collections import defaultdict
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from .common import *
from .cohort import Family
from .decoding import solve, solve_geometry
from .inference import summary
from .design import CFG, PRIMARY

TEAL = "#087b72"
RUST = "#ad4b35"
BLUE = "#4c669b"
GRAY = "#74818a"
INK = "#183642"
PALETTE = {"qwen": TEAL, "phi": RUST, "nemo": BLUE}


def fig(rows, cols, h=3.7, w=11):
    return plt.subplots(rows, cols, figsize=(w, h), squeeze=False, layout="constrained")


def save(f, name):
    FIG.mkdir(parents=True, exist_ok=True)
    f.savefig(
        FIG / (name + ".pdf"),
        metadata={
            "Creator": "Persona Associations",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    svg = FIG / (name + ".svg")
    f.savefig(
        svg,
        metadata={"Creator": "Persona Associations", "Date": "2026-12-14"},
    )
    # Matplotlib puts a space before each newline in SVG path coordinates.
    svg.write_text("\n".join(line.rstrip(" \t") for line in svg.read_text().splitlines()) + "\n")
    plt.close(f)


def textrows(path):
    with gzip.open(path, "rt") as stream:
        return list(csv.DictReader(stream))


def bars(ax, est, labels, colors):
    for i, (s, color) in enumerate(zip(est, colors)):
        if s["mean"] is None:
            continue
        ax.plot([s["lo"], s["hi"]], [i, i], lw=2, color=color)
        ax.scatter(s["mean"], i, s=34, color=color, zorder=3)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.15)


def line(ax, x, stats, c, label):
    xx = list(range(len(x)))
    means = [v["mean"] for v in stats]
    ax.plot(xx, means, marker="o", ms=4, c=c, label=label)
    ax.fill_between(
        xx,
        [v["lo"] for v in stats],
        [v["hi"] for v in stats],
        color=c,
        alpha=0.13,
        linewidth=0,
    )
    ax.set_xticks(xx, [str(v) for v in x])
    ax.grid(axis="y", alpha=0.15)


def retrospective_cases(rows):
    selected = []
    for model in ("qwen", "phi"):
        families = [r for r in rows if r["model"] == model and r["natural"] == "True"]
        margin = tensor([float(row["margin"]) for row in families])
        for label, index in (
            ("largest positive margin", margin.argmax()),
            ("largest reversed margin", margin.argmin()),
            ("closest to a tie", margin.abs().argmin()),
        ):
            selected.append((label, families[int(index)]))
    return selected


def cases_plate(model, fid, edges):
    vals = [
        r
        for r in edges
        if r["model"] == model and r["family"] == fid and r["response"] != "<other>"
    ]
    keys = (
        ("AB1", "BA1", "AB2", "BA2")
        if fid.startswith("P")
        else ("p_AB1", "p_BA1", "p_AB2", "p_BA2")
    )
    opts = {
        c: sorted(
            [r for r in vals if r["cue"] == c],
            key=lambda r: -sum(float(r[k]) for k in keys),
        )[:2]
        for c in CORE
    }
    f, axes = fig(2, 2, 6.5, 11.4)
    for panel, (ax, k) in enumerate(zip(axes.flat, keys)):
        ax.axis("off")
        ax.set(xlim=(-0.06, 1.05), ylim=(-0.6, 5.8))
        ax.set_title(
            ("AB" if panel % 2 == 0 else "BA") + "  ·  wording " + str(panel // 2 + 1),
            loc="left",
            fontsize=12,
        )
        for j, c in enumerate(CORE):
            y = 5 - j
            ax.text(0, y, c, va="center", fontweight="bold", fontsize=10, color=INK)
            for w, r in enumerate(opts[c]):
                p = float(r[k])
                ey = y + (0.19 if w == 0 else -0.19)
                ax.add_patch(
                    FancyArrowPatch(
                        (0.22, y),
                        (0.62, ey),
                        arrowstyle="-|>",
                        color=TEAL,
                        linewidth=0.5 + 4 * p,
                        mutation_scale=7 + 5 * p,
                        alpha=0.26 + 0.7 * p,
                    )
                )
                ax.text(
                    0.65,
                    ey,
                    r["response"] + "  " + f"{100 * p:.1f}%",
                    va="center",
                    fontsize=8.5,
                    color=INK,
                )
    save(f, "fingerprint_" + model + "_" + fid)
    # Display the strongest signed terms by absolute contribution with the residual labeled.
    vals = [r for r in edges if r["model"] == model and r["family"] == fid]
    order = sorted(vals, key=lambda r: -abs(float(r["contribution"])))[:12]
    f, aa = fig(1, 2, 4.1, 11.4)
    for i, r in enumerate(order):
        a, b, c, d = [float(r[k]) for k in keys]
        strong = a > b and c > d
        weak = a < b and c < d
        color = TEAL if strong else BLUE if weak else RUST
        aa[0, 0].barh(i, 1e4 * float(r["contribution"]), color=color)
        aa[0, 1].plot(
            [100 * (a - b), 100 * (c - d)], [i + 0.13, i - 0.13], c="#a9b2ba", lw=0.9
        )
        aa[0, 1].scatter(100 * (a - b), i + 0.13, c=TEAL, s=20)
        aa[0, 1].scatter(100 * (c - d), i - 0.13, c=RUST, s=20)
    for ax in aa.flat:
        ax.invert_yaxis()
        ax.axvline(0, color=GRAY, lw=0.7)
    aa[0, 0].set_yticks(
        range(len(order)),
        [r["cue"] + " → " + r["response"].replace("<other>", "other") for r in order],
    )
    aa[0, 1].set_yticks([])
    aa[0, 0].set_xlabel("Signed contribution  ×  10,000")
    aa[0, 1].set_xlabel("AB minus BA  ·  percentage points")
    aa[0, 0].set_title("Contribution to the paired match", loc="left")
    aa[0, 1].set_title("Change in wording 1 and wording 2", loc="left")
    save(f, "contributions_" + model + "_" + fid)


def run(args, device):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "svg.hashsalt": "P5-529173",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    main = read(OUT / "primary.json")
    sec = read(OUT / "secondary.json")
    dec = sec["decoders"]
    controls = read(OUT / "control_checks.json")
    fs = read(DATA / "families.json")
    rows = read_rows(OUT / "tables/families.csv")
    edges = textrows(OUT / "tables/edges.csv.gz")
    old = textrows(OUT / "discovery/edges.csv.gz")
    for m, id in (("qwen", "F31"), ("phi", "F27"), ("qwen", "P016"), ("phi", "P017")):
        cases_plate(m, id, edges if id.startswith("P") else old)
    for _, row in retrospective_cases(rows):
        cases_plate(row["model"], row["family"], edges)
    f, ax = fig(1, 3, 3.4, 12)
    for j, name in enumerate(("qwen", "phi")):
        res = main[name]["natural"]
        s = res["h1"]["accuracy"]
        ax[0, 0].plot([s["lo"], s["hi"]], [j, j], color=PALETTE[name], lw=2)
        ax[0, 0].scatter(s["mean"], j, color=PALETTE[name])
        for k, metric in enumerate(("matched", "mismatch", "gain")):
            d = res["h2"][metric]
            a = ax[0, 1] if k < 2 else ax[0, 2]
            y = j + (0.13 if k == 0 else -0.13 if k == 1 else 0)
            a.plot([d["lo"], d["hi"]], [y, y], color=PALETTE[name], lw=1.8)
            a.scatter(
                d["mean"],
                y,
                marker="o" if k != 1 else "s",
                s=30,
                color=PALETTE[name],
                facecolor="white" if k == 1 else PALETTE[name],
                zorder=3,
            )
    for a in ax.flat:
        a.set_yticks([0, 1], ["Qwen", "Phi"])
        a.set_ylim(1.6, -0.6)
        a.grid(axis="x", alpha=0.15)
    ax[0, 0].axvline(0.5, ls=":", c=GRAY)
    ax[0, 0].axvline(0.6, ls="--", c=GRAY)
    ax[0, 0].set_xlabel("Fraction correct")
    ax[0, 0].set_title("Cross-wording recovery", loc="left")
    ax[0, 1].set_title("Four-condition geometry", loc="left")
    ax[0, 1].set_xlabel("Pearson correlation  ·  ● paired  □ mismatched")
    ax[0, 2].set_title("Family-specific excess", loc="left")
    ax[0, 2].set_xlabel("Paired minus mismatched correlation")
    ax[0, 2].axvline(0, c=GRAY, ls=":")
    save(f, "primary")
    families = [r for r in rows if r["natural"] == "True"]
    f, ax = fig(1, 2, 4, 11)
    for a, m in zip(ax.flat, ("qwen", "phi")):
        rr = [r for r in families if r["model"] == m]
        x = [float(r["edge_correlation"]) for r in rr]
        y = [float(r["rdm_r"]) for r in rr]
        a.scatter(
            x,
            y,
            c=[TEAL if float(r["margin"]) > 0 else RUST for r in rr],
            alpha=0.67,
            s=19,
        )
        a.axvline(0, c=GRAY, lw=0.6)
        a.axhline(0, c=GRAY, lw=0.6)
        a.set(
            xlim=(-1.03, 1.03),
            ylim=(-1.03, 1.03),
            xlabel="Signed edge correlation",
            ylabel="Across-wording RDM correlation",
            title=m.title() + "  ·  " + str(len(rr)) + " families",
        )
    save(f, "edge_geometry")
    for m in ("qwen", "phi"):
        a = Family(m, fs[16])
        ff = next(
            (
                ff
                for ff in fs[32:]
                if ff["index"] % 16 == 0
                and (ff["domains"][0] == ff["domains"][1])
                == (fs[16]["domains"][0] == fs[16]["domains"][1])
            ),
            fs[32],
        )
        b = Family(m, ff)
        p = a.get()
        d = rdm(p)
        dm = rdm(b.get()[1])
        maximum = float(torch.stack([d.max(), dm.max()]).max()) * 1000
        f, ax = fig(1, 3, 3.8, 11)
        for panel, (z, lab) in enumerate(
            zip(
                [d[0], d[1], dm],
                [
                    "P016 · wording 1",
                    "P016 · wording 2",
                    ff["id"] + " · mismatched wording 2",
                ],
            )
        ):
            aa = ax[0, panel]
            im = aa.imshow((z * 1000).tolist(), vmin=0, vmax=maximum, cmap="viridis")
            aa.set_xticks(range(4), ["AB", "BA", "W₀", "W₁"])
            aa.set_yticks(range(4), ["AB", "BA", "W₀", "W₁"])
            aa.set_title(lab, fontsize=11)
            for u in range(4):
                for v in range(4):
                    aa.text(
                        v,
                        u,
                        f"{float(z[u, v]) * 1000:.2f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="black"
                        if float(z[u, v]) * 1000 > maximum * 0.64
                        else "white",
                    )
        f.colorbar(
            im, ax=list(ax.flat), shrink=0.73, label="Squared Hellinger  ×  1,000"
        )
        save(f, "rdm_" + m)
        # Joint MDS on the eight measured networks, aligned in one common named-event coordinate system.
        z = coarsen(p).sqrt().flatten(0, 1).flatten(1)
        z = z - z.mean(0)
        u, s, v = torch.linalg.svd(z, full_matrices=False)
        xy = u[:, :2] * s[:2]
        xy *= torch.where(xy.gather(0, xy.abs().argmax(0)[None]) < 0, -1, 1)
        f, aa = fig(1, 2, 4.3, 10.7)
        for r in (0, 1):
            for k, arm in enumerate(["AB", "BA", "W₀", "W₁"]):
                x, y = xy[4 * r + k].tolist()
                aa[0, 0].scatter(x, y, c=(TEAL, RUST)[r], marker=("o", "s")[r])
                aa[0, 0].annotate(
                    arm, (x, y), xytext=(3, 5), textcoords="offset points", fontsize=8
                )
        aa[0, 0].set(
            xlabel="First square-root coordinate component",
            ylabel="Second component",
            title="P016  ·  shared projection",
        )
        perm = torch.randperm(4, device=GPU, generator=rng(298))
        qry = p[1][perm]
        n, j, lp, cost = solve(p[0], qry, 0.01)
        geometry = solve_geometry(d[0], rdm(qry))
        target = j[0]
        aa[0, 1].axis("off")
        aa[0, 1].set(
            xlim=(0, 1),
            ylim=(-0.6, 3.65),
            title="Joint assignment  ·  anonymous queries",
        )
        for k, arm in enumerate(["AB", "BA", "W₀", "W₁"]):
            aa[0, 1].text(0.01, 3 - k, "Query " + chr(65 + k), va="center")
            aa[0, 1].text(0.78, 3 - k, arm, va="center")
            aa[0, 1].plot(
                [0.23, 0.74],
                [3 - k, 3 - int(target[k])],
                lw=2,
                c=TEAL if int(target[k]) == int(perm[k]) else RUST,
            )
        save(f, "projection_" + m)
    f, ax = fig(1, 3, 3.7, 12)
    for m in ("qwen", "phi"):
        vals = [dec[f"{m}/core/{k}/-1/natural"] for k in (2, 4, 8)]
        for aa, k, title in zip(
            ax.flat,
            ("D1", "D2", "D3"),
            (
                "Single-query identification",
                "Joint assignment, per item",
                "Distances alone, per item",
            ),
        ):
            line(aa, [2, 4, 8], [s[k] for s in vals], PALETTE[m], m.title())
            aa.set(
                title=title,
                xlabel="Candidate histories",
                ylabel="Fraction correct",
                ylim=(-0.04, 1.04),
            )
    for aa in ax.flat:
        aa.plot([0, 1, 2], [0.5, 0.25, 0.125], ls=":", c=GRAY, label="Chance")
    ax[0, 0].legend(fontsize=8)
    save(f, "multiway")
    f, ax = fig(2, 2, 6.4, 11.5)
    lags = CFG["lags"]
    for m in ("qwen", "phi"):
        vals = [dec[f"{m}/lag/4/{t}/natural"] for t in lags]
        for aa, key, lab in zip(
            ax.flat,
            ("binary", "geometry_r", "D3", "TV"),
            (
                "Binary joint recovery",
                "Cross-wording geometry",
                "Four-way distance-only accuracy",
                "Absolute displacement, TV",
            ),
        ):
            line(aa, lags, [s[key] for s in vals], PALETTE[m], m.title())
            aa.set_title(lab, loc="left")
            aa.set_xlabel("Common intervening exchanges")
    ax[0, 0].axhline(0.5, ls=":", c=GRAY)
    ax[1, 0].axhline(0.25, ls=":", c=GRAY)
    ax[0, 1].axhline(0, ls=":", c=GRAY)
    ax[0, 0].legend()
    save(f, "temporal")
    f, ax = fig(1, 2, 3.9, 11)
    for m in ("qwen", "phi"):
        v = [dec[f"{m}/lag/4/{t}/natural"] for t in lags]
        a = ax[0, 0]
        b = ax[0, 1]
        x = list(range(len(lags)))
        for aa, key, title in (
            (a, "D1_bits", "Four-order query"),
            (b, "D2_permutation_bits", "Whole four-order permutation"),
        ):
            val = [
                dict(mean=z[key]["estimate"], lo=z[key]["lo"], hi=z[key]["hi"])
                for z in v
            ]
            line(aa, lags, val, PALETTE[m], m.title())
            aa.set(
                title=title,
                xlabel="Common intervening exchanges",
                ylabel="Fano lower bound (bits)",
            )
    ax[0, 0].legend()
    save(f, "information_lag")
    policies = read_rows(OUT / "tables/cue_policies.csv")
    f, ax = fig(1, 2, 4.1, 11.5)
    for a, m in zip(ax.flat, ("qwen", "phi")):
        for typ, c in (
            ("development_contribution", TEAL),
            ("other_model", BLUE),
            ("random", GRAY),
            ("middle_entropy", RUST),
        ):
            stats = [
                summary(
                    [
                        float(r["correct"])
                        for r in policies
                        if r["model"] == m
                        and r["natural"] == "True"
                        and r["policy"] == typ
                        and int(r["n"]) == n
                    ]
                )
                for n in (1, 2, 4, 8, 16, 32, 64)
            ]
            a.plot(
                range(7),
                [v["mean"] for v in stats],
                c=c,
                marker="o",
                ms=4,
                label=typ.replace("_", " "),
            )
        a.axhline(0.5, ls=":", c=GRAY)
        a.set_xticks(range(7), [1, 2, 4, 8, 16, 32, 64])
        a.set(
            xlabel="Available probes",
            ylabel="Binary joint accuracy",
            ylim=(-0.02, 1.02),
            title=m.title(),
        )
    ax[0, 1].legend(fontsize=8, ncol=2)
    save(f, "cue_count")
    f, ax = fig(1, 3, 3.6, 12)
    for m in ("qwen", "phi"):
        rr = [r for r in families if r["model"] == m]
        c = PALETTE[m]
        stats = [
            summary([float(r["correct"] if k == 0 else r[f"drop_{k}"]) for r in rr])
            for k in range(6)
        ]
        line(ax[0, 0], range(6), stats, c, m.title())
        prof = [r for r in read_rows(OUT / "tables/cue_profile.csv") if r["model"] == m]
        ax[0, 1].scatter(
            [float(r["entropy"]) for r in prof],
            [float(r["accuracy"]) for r in prof],
            s=16,
            c=c,
            alpha=0.55,
        )
        ax[0, 2].scatter(
            [100 * float(r["TV"]) for r in rr],
            [float(r["rdm_r"]) for r in rr],
            s=14,
            c=c,
            alpha=0.50,
        )
    ax[0, 0].set(
        xlabel="Largest |cue contribution| removed",
        ylabel="Fraction correct",
        title="Deletion sensitivity",
    )
    ax[0, 0].legend(fontsize=8)
    ax[0, 1].set(
        xlabel="Development entropy (nats)",
        ylabel="Single-cue accuracy",
        title="Independent cues",
    )
    ax[0, 2].set(
        xlabel="TV displacement (pp)",
        ylabel="RDM correlation",
        title="Magnitude and geometry",
    )
    save(f, "cue_diagnostics")
    f, ax = fig(1, 3, 3.8, 12.2)
    bins = []
    for model, fid, geometry_ax in zip(("qwen", "phi"), ("P016", "P017"), ax[0, 1:]):
        rr = [r for r in families if r["model"] == model]
        tv = tensor([float(r["TV"]) for r in rr]) * 100
        correct = tensor([float(r["correct"]) for r in rr])
        x, y, lo, hi = [], [], [], []
        for quartile, take in enumerate(tv.argsort(stable=True).tensor_split(4), 1):
            stat = summary(correct[take])
            center = float(tv[take].mean())
            x.append(center)
            y.append(stat["mean"])
            lo.append(stat["mean"] - stat["lo"])
            hi.append(stat["hi"] - stat["mean"])
            bins.append(
                dict(
                    model=model,
                    quartile=quartile,
                    n=stat["n"],
                    mean_tv_pp=center,
                    min_tv_pp=float(tv[take].min()),
                    max_tv_pp=float(tv[take].max()),
                    accuracy=stat["mean"],
                    lo=stat["lo"],
                    hi=stat["hi"],
                )
            )
        ax[0, 0].errorbar(
            x, y, yerr=[lo, hi], color=PALETTE[model], marker="o", capsize=3, label=model.title()
        )
        family = next(item for item in fs if item["id"] == fid)
        dist = upper(rdm(Family(model, family).get())) * 1000
        limit = float(dist.max()) * 1.08
        geometry_ax.plot([0, limit], [0, limit], color=GRAY, ls=":", lw=1)
        for idx, marker, color in (([1, 2, 3, 4], "o", GRAY), ([0], "s", TEAL), ([5], "D", RUST)):
            geometry_ax.scatter(*dist[:, idx].tolist(), marker=marker, color=color, s=42, zorder=3)
        geometry_ax.set(
            xlim=(0, limit),
            ylim=(0, limit),
            xlabel="Wording 1 distance  ×  1,000",
            ylabel="Wording 2 distance  ×  1,000",
            title=model.title() + "  ·  " + fid,
        )
        geometry_ax.set_aspect("equal", adjustable="box")
    ax[0, 0].axhline(0.5, color=GRAY, ls=":", lw=1)
    ax[0, 0].set(
        xlabel="Mean AB–BA TV (percentage points)",
        ylabel="Binary joint accuracy",
        ylim=(-0.02, 1.03),
        title="Families by displacement",
    )
    ax[0, 0].legend(fontsize=8)
    write_rows(OUT / "tables/displacement_quartiles.csv", bins)
    save(f, "displacement_recovery")
    f, ax = fig(1, 2, 4, 11)
    cross = read_rows(OUT / "tables/cross.csv")
    ax[0, 0].scatter(
        [1e3 * float(r["qwen"]) for r in cross],
        [1e3 * float(r["phi"]) for r in cross],
        s=20,
        c=BLUE,
        alpha=0.65,
    )
    ax[0, 0].axhline(0, color=GRAY, lw=0.6)
    ax[0, 0].axvline(0, color=GRAY, lw=0.6)
    ax[0, 0].set(
        xlabel="Qwen margin  ×  1,000",
        ylabel="Phi margin  ×  1,000",
        title="Within-model matching margins",
    )
    for model, c in (("qwen-to-phi", TEAL), ("phi-to-qwen", RUST)):
        line(
            ax[0, 1],
            [2, 4, 8],
            [dec[f"{model}/architecture/{k}/-1/natural"]["D2"] for k in (2, 4, 8)],
            c,
            model.replace("-to-", " → "),
        )
    ax[0, 1].plot([0, 1, 2], [0.5, 0.25, 0.125], c=GRAY, ls=":")
    ax[0, 1].legend()
    ax[0, 1].set(
        xlabel="Candidate histories",
        ylabel="Fraction correct",
        title="Cross-model joint assignment",
    )
    save(f, "architecture")
    f, ax = fig(1, 2, 4, 11)
    inter = read(OUT / "tables/interventions.json")
    methods = [
        "full",
        "probe",
        "suffix",
        "both",
        "matched_early",
        "unrelated",
        "neutral",
    ]
    for a, m in zip(ax.flat, ("qwen", "phi")):
        est = [
            summary(
                [
                    100 * r["TV"]
                    for r in inter
                    if r["model"] == m and r["method"] == k and r["natural"]
                ]
            )
            for k in methods
        ]
        bars(
            a,
            est,
            [
                "Full access",
                "Probe restriction",
                "Suffix restriction",
                "Combined restriction",
                "Matched early span",
                "Unrelated span",
                "Neutral replacement",
            ],
            [PALETTE[m]] * len(est),
        )
        a.set(xlabel="Mean AB–BA TV (percentage points)", title=m.title())
    save(f, "access")
