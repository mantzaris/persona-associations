"""Network, transfer, lag and individual conversation plates from released scientific measurements."""

from phase7_figures import *


def ticks(ax, n, labels, x=True, step=8):
    ix = list(range(0, n, step))
    if x:
        ax.set_xticks(
            ix, [labels[t] for t in ix], rotation=58, ha="right", fontsize=6.5
        )
    else:
        ax.set_yticks(ix, [labels[t] for t in ix], fontsize=6.5)


def networks():
    for m in MOD:
        z = np.load(OUT / "networks" / (m + "_plates.npz"))
        o = z["sorted_cues"]
        i = z["sorted_responses"]
        so = z["source_roles"][o]
        ta = z["target_roles"][i]
        f, axs = figaxes(2, 2, w=9.4, h=7.2)
        common = (
            z["neutral"],
            z["neutral"][o][:, i],
            z["block_prediction"][o][:, i],
            z["neutral_residual"][o][:, i],
        )
        groups = (so, ta)
        for j, (a, ax, title) in enumerate(
            zip(
                common,
                axs,
                [
                    "Measured in word order",
                    "Measured in population order",
                    "Fitted 8 × 8 co-block model",
                    "Measured minus fitted",
                ],
            )
        ):
            gridheat(f, ax, a, title, j == 3, 1.0, units="Probability")
            names = [WORDS[t] for t in i] if j else WORDS
            ticks(ax, 64, names, True)
            ticks(ax, 64, [WORDS[t] for t in o] if j else WORDS, False)
            if j:
                for v in np.where(so[1:] != so[:-1])[0]:
                    ax.axhline(v + 0.5, color="#788A88", lw=0.32, alpha=0.7)
                for v in np.where(ta[1:] != ta[:-1])[0]:
                    ax.axvline(v + 0.5, color="#788A88", lw=0.32, alpha=0.7)
        save(f, "C_matrix_" + m)
        f, axs = figaxes(2, h=4.2)
        b = z["block_conditional"]
        sem = read("semantics")["models"][m]["groups"]["co_dc_8"]
        y = [q["words"][0] for q in sem["source"]["members"]]
        x = [q["words"][0] for q in sem["destination"]["members"]]
        gridheat(f, axs[0], b, "Neutral block probability", limit=1.0, labels=(y, x))
        gridheat(
            f,
            axs[1],
            z["assigned_block_mean"],
            "U004 order change",
            signed=True,
            labels=(y, x),
            units="Square-root coefficient",
        )
        for ax in axs:
            ax.set_xlabel("Representative response word")
            ax.set_ylabel("Representative cue word")
            ax.tick_params(axis="x", labelrotation=50)
        save(f, "C_block_laws_" + m)
        f, axs = figaxes(2, 2, w=9.4, h=7.0)
        ab = z["assigned_core_laws"]
        for ax, arr, ttl in zip(
            axs,
            [ab[0], ab[1], z["assigned_raw_delta"], z["reproducible_change"]],
            [
                "Wording 1 · AB",
                "Wording 1 · BA",
                "Absolute change · AB minus BA",
                "Reproducible signed magnitude",
            ],
        ):
            signed = "minus" in ttl or "signed" in ttl
            gridheat(
                f,
                ax,
                arr[o][:, i],
                ttl,
                signed=signed,
                limit=(0.08 if signed else 1.0),
                units="Probability",
            )
            ticks(ax, 64, [WORDS[t] for t in i])
            ticks(ax, 64, [WORDS[t] for t in o], False)
        save(f, "D_reorganization_" + m)


def central():
    cases = read("networks/cases")
    for m in MOD:
        z = np.load(OUT / "networks" / (m + "_plates.npz"))
        ex = cases[m][0]
        f = plt.figure(figsize=(10.8, 6.3), layout="constrained")
        gs = f.add_gridspec(2, 3, height_ratios=[2.25, 1.1])
        axs = [f.add_subplot(gs[0, i]) for i in range(3)]
        sel = z["assigned_source"]
        tar = z["assigned_target"]
        for ax, x, n, lab in zip(
            axs,
            [z["assigned_observed"], z["assigned_predicted"], z["assigned_actual"]],
            [sel, tar, tar],
            [
                "1   Observed · wording 1",
                "2   Predicted · frozen map",
                "3   Withheld · wording 2",
            ],
        ):
            img = gridheat(f, ax, x, lab, signed=True, limit=0.10, colorbar=False)
            ax.set_aspect("equal")
            ticks(ax, 32, [WORDS[j] for j in n], step=5)
            ticks(ax, 32, [WORDS[j] for j in n], False, step=5)
        heatbar(f, img, axs, True, "AB − BA, square-root probability",
                location="right", fraction=0.032, pad=0.012, shrink=0.80)
        records["case-" + m + "-family"] = dict(family=ex["id"], angle=ex["angle"])
        for j, e in enumerate(ex["examples"]):
            ax = f.add_subplot(gs[1, j])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis("off")
            good = e["edge_kind"] == "same_sign"
            cc = Q if good else P
            ax.text(
                0,
                1,
                ("Agreement" if good else "Reversal") + " on one target edge",
                fontsize=10,
                fontweight="bold",
                color=cc,
                va="top",
            )
            observed = " → ".join(e["source"])
            target = " → ".join(e["target"])
            ax.text(0, 0.72, "Observed   " + observed, fontsize=9.5)
            ax.text(0, 0.53, "Withheld   " + target, fontsize=9.5)
            ax.text(
                0,
                0.30,
                "Predicted   "
                + format(e["predicted_sqrt"], "+.4g")
                + "\nMeasured   "
                + format(e["actual_sqrt"], "+.4g"),
                fontsize=9,
                color=cc,
                linespacing=1.4,
                va="top",
            )
        spec = read("observers")["models"][m]
        cfg = spec["methods"][spec["choices"]["population"].split(".")[0]]
        ax = f.add_subplot(gs[1, 2])
        ax.axis("off")
        ax.text(0, 1, N[m] + " population map for " + ex["id"], fontsize=10,
                fontweight="bold", va="top")
        ax.text(0, 0.74, f'{cfg["k"]} cue and {cfg["k"]} response roles\n'
                f'Rank {cfg["rank"]}, fitted on historical families',
                fontsize=9, va="top", linespacing=1.45)
        ax.text(0, 0.36, "32 observed and 32 withheld words\n"
                f'Family cosine over 16 views   {ex["angle"]:+.3f}',
                fontsize=9, va="top", linespacing=1.45)
        save(f, "F_disjoint_example_" + m)
        for typ in ("assigned", "most_reversed"):
            c = next(v for v in cases[m] if v["type"] == typ)
            f, axs = figaxes(2, h=3.8)
            for j, ax in enumerate(axs):
                xy = [
                    [v["delta_percentage_points"][j], v["cue"] + " → " + v["response"]]
                    for v in c["concepts"]
                ]
                ys = np.arange(len(xy))[::-1]
                vx = [w[0] for w in xy]
                ax.barh(ys, vx, color=[Q if v >= 0 else P for v in vx], height=0.52)
                ax.axvline(0, color=GREY, lw=0.8)
                ax.set_yticks(ys, [v[1] for v in xy], fontsize=8)
                ax.set_xlabel("AB minus BA, probability points")
                top(ax, "Wording " + str(j + 1))
                clean(ax, False)
            common_range(axs, "x")
            save(f, "I_concepts_" + m + "_" + typ)


def transfer(stage):
    d = read("transfer_" + stage)
    f, axs = figaxes(2, h=3.65)
    for ax, m in zip(axs, MOD):
        rows = [r for r in d["rows"] if r["source"] == m]
        for j, (name, lab, c) in enumerate(
            (
                ("zero_shot", "Source only", GREY),
                ("neutral_alignment", "Neutral alignment", Q),
                ("paired_development", "Paired training", P),
            )
        ):
            keys = ["co_dc", "degree_corrected", "mixed", "spectral", "shared_semantic"]
            ys = [
                next(
                    v["accuracy"]["mean"]
                    for v in rows
                    if v["regime"] == name and v["method"] == k
                )
                for k in keys
            ]
            curve(
                ax,
                np.arange(len(keys)) + (j - 1) * 0.10,
                ys,
                "xf-" + stage + m + name,
                color=c,
                label=lab,
                ls="none",
                marker="o",
                ms=6,
            )
        raw = next(
            v["accuracy"]["mean"]
            for v in rows
            if v["regime"] == "zero_shot" and v["method"] == "raw_sqrt"
        )
        ax.axhline(raw, color=DARK, ls=":", label="Raw source")
        chance(ax)
        ax.set_xticks(
            range(5),
            ["Co-block", "Propensity", "Mixed", "Spectral", "Semantic"],
            rotation=28,
            ha="right",
        )
        ax.set_ylabel("Cross-architecture recovery")
        ax.set_ylim(0.23, 1.01)
        top(ax, N[m] + " → " + N[MOD[1 - MOD.index(m)]])
        clean(ax)
    legend(axs[1], loc="lower right")
    save(f, "G_transfer_" + stage)
    if stage == "fresh":
        d = d["alignments"]["qwen_to_phi"]
        f, axs = figaxes(2, h=4)
        for ax, k, t in zip(
            axs, ["out_overlap", "in_overlap"], ["Source roles", "Destination roles"]
        ):
            a = np.asarray(d[k])
            img = ax.pcolormesh(
                np.arange(9) - 0.5,
                np.arange(9) - 0.5,
                a,
                cmap=sequential,
                vmin=0,
                vmax=max(map(max, d[k])),
                shading="flat",
            )
            ax.set_ylim(7.5, -0.5)
            for i in range(8):
                for j in range(8):
                    if a[i, j]:
                        ax.text(
                            j,
                            i,
                            str(int(a[i, j])),
                            ha="center",
                            va="center",
                            fontsize=8,
                            color="white" if a[i, j] > 0.6 * a.max() else DARK,
                        )
            ax.set_xticks(range(8), range(1, 9))
            ax.set_yticks(range(8), range(1, 9))
            ax.set_xlabel("Phi population")
            ax.set_ylabel("Qwen population")
            top(ax, t)
        save(f, "G_role_overlap")


def temporal():
    d = read("temporal")
    lag = d["lags"]
    f, axs = figaxes(2, h=3.7)
    for ax, m in zip(axs, MOD):
        c = d["models"][m]["curves"]
        for k, label, col in (
            ("edge_persistence_from_zero", "Edge level", P),
            ("block_persistence_from_zero", "Block level", Q),
        ):
            v = [x["complete"][k] for x in c]
            curve(
                ax,
                range(len(lag)),
                [w["mean"] for w in v],
                "time-" + m + k,
                color=col,
                marker=".",
                label=label,
            )
            ax.fill_between(
                range(len(lag)),
                [w["lo"] for w in v],
                [w["hi"] for w in v],
                color=col,
                alpha=0.12,
            )
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_xticks(range(len(lag)), lag)
        ax.set_xlabel("Common intervening exchanges")
        ax.set_ylabel("Cosine to other wording at lag zero")
        top(ax, N[m])
        clean(ax)
    legend(axs[1])
    common_range(axs, "y")
    save(f, "H_temporal_persistence")
    f, axs = figaxes(2, h=3.6)
    for ax, m in zip(axs, MOD):
        z = np.load(OUT / "temporal" / (m + ".npz"))
        vals = z["interactions"][0, :, 0]
        for i, j, c in ((0, 0, Q), (2, 4, P), (5, 2, PUR), (7, 7, GREEN)):
            curve(
                ax,
                range(len(lag)),
                vals[:, i, j],
                "traj-" + m + str(i) + str(j),
                color=c,
                marker=".",
                label=str(i + 1) + " → " + str(j + 1),
            )
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_xticks(range(len(lag)), lag)
        ax.set_xlabel("Common intervening exchanges")
        ax.set_ylabel("Signed block-probability change")
        top(ax, N[m])
        clean(ax)
        legend(ax, ncol=2)
    common_range(axs, "y")
    save(f, "H_interaction_trajectories")
    for m in MOD:
        z = np.load(OUT / "temporal" / (m + ".npz"))
        a = z["fixed_nodes_signed"]
        f, axs = figaxes(4, h=2.8, w=10.6)
        for ax, j in zip(axs, (0, 3, 5, 7)):
            gridheat(f, ax, a[j], "Lag " + str(lag[j]), signed=True, limit=0.12)
            ax.set_xticks([])
            ax.set_yticks([])
        save(f, "H_snapshots_" + m)


def extension():
    d = read("vocabulary_archive")["rows"]
    f, axs = figaxes(2, h=3.8)
    groups = ((64, 128), (64, 256), (128, 256))
    for ax, m in zip(axs, MOD):
        for j, (k, lab, c) in enumerate(
            (
                ("population", "Population", Q),
                ("ridge_cur", "Regularized CUR", P),
                ("independent_strength", "Strength product", GREY),
            )
        ):
            ys = [
                next(
                    r["h2"]
                    for r in d
                    if r["model"] == m
                    and r["known"] == n
                    and r["n"] == v
                    and r["k"] == 8
                    and r["method"] == k
                )
                for n, v in groups
            ]
            curve(
                ax,
                np.arange(3) + (j - 1) * 0.14,
                ys,
                "outvocab-" + k + m,
                marker="o",
                ls="none",
                color=c,
                label=lab,
                ms=7,
            )
        ax.set_xticks(range(3), ["64 → 128", "64 → 256", "128 → 256"])
        top(ax, N[m])
        ax.set_xlabel("Established and expanded vocabulary sizes")
        ax.set_ylabel("Held new-word squared Hellinger loss")
        clean(ax)
    legend(axs[1])
    save(f, "C_vocabulary_expansion")


def main():
    opt = sys.argv[1:]
    if opt == ["--early"]:
        audit()
        structure()
        populations()
        mechanisms("archive")
        extension()
    else:
        assert not opt
        audit()
        structure()
        populations()
        semantics()
        networks()
        mechanisms("archive")
        mechanisms("fresh")
        for stage in ("archive", "fresh"):
            compression(stage)
            transfer(stage)
        central()
        primary()
        temporal()
        extension()
        import phase7_network_plates

        phase7_network_plates.run()
        (OUT / "figure_coordinates.json").write_text(
            json.dumps(records, indent=2, allow_nan=False) + "\n"
        )
    print("Rendered", len(list(FIG.glob("*.pdf"))), "PDF plates")


if __name__ == "__main__":
    main()
