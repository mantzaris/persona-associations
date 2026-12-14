"""Fixed-layout signed networks, cumulative contributions, and sensitivity plates."""

from phase4.drawing import probability_graph
from phase4.graphs import k_mask
from .common import *
from .figures import fig, save, bars, line, PALETTE, TEAL, RUST, BLUE, GRAY, INK
from .cohort import Family
from .design import CFG, PRIMARY
from .inference import summary
from matplotlib.patches import FancyArrowPatch
import matplotlib.pyplot as plt
import math


def run(args, device):
    plt.rcParams.update(
        {
            "svg.hashsalt": "P5-529173",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "legend.frameon": False,
        }
    )
    f = read(DATA / "families.json")[16]
    layout = load_arrays(OUT / "networks/layout.npz")
    xy, com, inc = [layout[k] for k in ("xy", "communities", "incoming")]
    points = xy.tolist()
    for m in ("qwen", "phi"):
        g = Family(m, f, "dense")
        p = g.get(arms=("AB", "BA"))
        names = g.meta["cues"]
        pooled = p.mean((0, 1))
        mask = k_mask(pooled, 2)
        fs, axes = fig(2, 2, 7.9, 11.4)
        for ax, z, label in zip(
            axes.flat,
            p.flatten(0, 1),
            ("AB · wording 1", "BA · wording 1", "AB · wording 2", "BA · wording 2"),
        ):
            probability_graph(
                ax, names, xy, com, inc, z, mask, label_count=11, scale=1.0, log_reference=0.005
            )
            for label_text in ax.texts:
                label_text.set_fontsize(9.2)
            ax.set_title(label, fontsize=12)
        save(fs, "square_" + m)
        fs, axes = fig(1, 2, 4.9, 11.5)
        ax = axes[0, 0]
        ax.set_aspect("equal")
        ax.axis("off")
        e = decomposition(p)
        v = e.sum(-1)
        named = e[:, :-1].clone()
        named.fill_diagonal_(0)
        ix = named.abs().flatten().topk(26).indices
        draw = {}
        delta = p[:, 0] - p[:, 1]
        precision = read(OUT / f"precision/{m}_P000.json")
        floor = 2 * max(precision["direct_max"], precision["batch_cache_max"])
        maxpart = float(named.abs().max())
        for i in ix.tolist():
            s, t = divmod(i, len(names))
            dirs = delta[:, s, t]
            cat = (
                "below sensitivity"
                if float(dirs.abs().min()) <= floor
                else "stronger in AB"
                if (dirs > 0).all()
                else "weaker in AB"
                if (dirs < 0).all()
                else "opposite changes"
            )
            color = {
                "stronger in AB": TEAL,
                "weaker in AB": BLUE,
                "opposite changes": RUST,
                "below sensitivity": GRAY,
            }[cat]
            strength = float(named[s, t].abs()) / max(maxpart, 1e-30)
            ax.add_patch(
                FancyArrowPatch(
                    points[s],
                    points[t],
                    arrowstyle="-|>",
                    connectionstyle="arc3,rad=.16",
                    shrinkA=3.5,
                    shrinkB=3.5,
                    linewidth=0.5 + 2.8 * math.sqrt(strength),
                    mutation_scale=8,
                    color=color,
                    alpha=0.83,
                )
            )
            draw[s] = True
            draw[t] = True
        ax.scatter(
            *zip(*points),
            s=(8 + 100 * (v.abs() / v.abs().max().clamp_min(1e-20)).sqrt()).tolist(),
            c=["#31545f" if j in draw else "#c2cbcd" for j in range(len(names))],
            zorder=3,
        )
        occupied = []
        for j in v.abs().argsort(descending=True).tolist():
            if j not in draw or len(occupied) >= 14:
                continue
            x, y = points[j]
            if any(abs(x - a) < 0.24 and abs(y - b) < 0.105 for a, b in occupied):
                continue
            occupied.append((x, y))
            ax.text(
                x + 0.015,
                y + 0.045,
                names[j],
                fontsize=8.5,
                weight="bold",
                bbox=dict(fc="white", ec="none", alpha=0.78, pad=0.2),
                zorder=4,
            )
        ax.set(
            xlim=(-1.17, 1.22),
            ylim=(-1.14, 1.18),
            title="Largest named edge contributions",
        )
        a = axes[0, 1]
        top = v.abs().argsort(descending=True)[:12]
        vals = (v[top] * 1e4).tolist()
        a.barh(range(len(top)), vals, color=[TEAL if n >= 0 else RUST for n in vals])
        a.set_yticks(range(len(top)), [names[j] for j in top])
        a.invert_yaxis()
        a.axvline(0, color=GRAY, lw=0.7)
        a.set(
            xlabel="Signed contribution  ×  10,000",
            title="Cues including their residual response",
        )
        save(fs, "signed_network_" + m)
    df = read_rows(OUT / "tables/cues.csv")
    fs, ax = fig(1, 2, 3.8, 11)
    for a, m in zip(ax.flat, ("qwen", "phi")):
        ids = sorted(
            {r["family"] for r in df if r["model"] == m and r["natural"] == "True"}
        )
        vv = tensor(
            [
                [
                    float(
                        next(
                            r
                            for r in df
                            if r["model"] == m and r["family"] == fid and r["cue"] == c
                        )["contribution"]
                    )
                    for c in CORE
                ]
                for fid in ids
            ]
        )
        ab = vv.abs().sort(descending=True).values.cumsum(1) / vv.abs().sum(
            1, keepdim=True
        ).clamp_min(1e-30)
        v = vv.gather(1, vv.abs().argsort(1, descending=True)).cumsum(1) / vv.abs().sum(
            1, keepdim=True
        ).clamp_min(1e-30)
        for z, c, lab in ((ab, TEAL, "Absolute share"), (v, RUST, "Signed share")):
            line(a, list(range(1, 7)), [summary(z[:, j]) for j in range(6)], c, lab)
        a.set(
            xlabel="Cues in decreasing absolute contribution",
            ylabel="Cumulative fraction of absolute total",
            title=m.title(),
        )
        a.legend(fontsize=9)
    save(fs, "cumulative")
    sec = read(OUT / "secondary.json")
    main = read(OUT / "primary.json")
    fs, ax = fig(1, 2, 3.9, 11.2)
    for a, m in zip(ax.flat, ("qwen", "phi")):
        src = sec["families"][m]
        vals = [
            main[m]["natural"]["h1"]["accuracy"],
            src["named_accuracy"],
            src["strict_accuracy"],
            src["embedding_distant_accuracy"],
            src["generic_correct"],
            src["residualized_accuracy"],
            src["faithful"],
        ]
        bars(
            a,
            vals,
            [
                "Full registered panel",
                "Named coordinates only",
                "Adjudicated distant cues",
                "Embedding-distant cues",
                "Within-topic control",
                "Text-model residual",
                "All content cards endorsed",
            ],
            [PALETTE[m]] * 7,
        )
        a.axvline(0.5, color=GRAY, ls=":")
        a.set(xlabel="Fraction correct", title=m.title())
    save(fs, "controls")
    inter = read(OUT / "tables/interventions.json")
    fs, ax = fig(1, 2, 3.9, 11.2)
    for a, m in zip(ax.flat, ("qwen", "phi")):
        am = read(OUT / f"access/{m}/P016.json")
        mat = tensor(
            [
                [
                    summary(
                        [
                            r["binary"]
                            for r in inter
                            if r["model"] == m
                            and r["natural"]
                            and r["method"] == "layer_" + str(l) + "_" + pos
                        ]
                    )["mean"]
                    for pos in am["positions"]
                ]
                for l in am["layers"]
            ]
        )
        im = a.imshow(mat.tolist(), vmin=0, vmax=1, cmap="RdBu_r")
        a.set_xticks(
            range(4), ["Question", "Digit", "Probe", "Prediction"], rotation=22
        )
        a.set_yticks(range(4), am["layers"])
        a.set(ylabel="Transformer layer", title=m.title())
        for j in range(4):
            for k in range(4):
                a.text(
                    k,
                    j,
                    f"{float(mat[j, k]):.2f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if abs(float(mat[j, k]) - 0.5) > 0.3 else INK,
                )
    fs.colorbar(im, ax=list(ax.flat), shrink=0.8, label="Binary matching accuracy")
    save(fs, "internal")
    dec = sec["decoders"]
    fs, ax = fig(1, 2, 3.7, 11.2)
    for a, m in zip(ax.flat, ("qwen", "phi")):
        ns = (1, 2, 4, 8, 16, 32, 64)
        for key, c, lab in (
            ("D1_bits", TEAL, "One anonymous query"),
            ("D2_permutation_bits", RUST, "Anonymous pair"),
        ):
            vals = [dec[f"{m}/expanded_{n}/2/-1/natural"][key] for n in ns]
            line(
                a,
                ns,
                [dict(mean=v["estimate"], lo=v["lo"], hi=v["hi"]) for v in vals],
                c,
                lab,
            )
        a.set(
            xlabel="Independent probes available",
            ylabel="Fano lower bound (bits)",
            title=m.title(),
        )
        a.legend(fontsize=8)
    save(fs, "information_cues")
