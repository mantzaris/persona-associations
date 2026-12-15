"""Labeled column-role paths, exact word evidence, and common-layout temporal networks."""

from phase7_figures import *
import math


def dyad(ax, source, target, role, tail, color):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    if source == target:
        ax.annotate(
            "",
            xy=(0.55, 0.65),
            xytext=(0.45, 0.65),
            arrowprops=dict(
                arrowstyle="-|>", color=color, connectionstyle="arc3,rad=-2.7", lw=1.7
            ),
        )
        ax.text(
            0.5,
            0.57,
            source,
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color=DARK,
        )
    else:
        ax.annotate(
            "",
            xy=(0.69, 0.59),
            xytext=(0.31, 0.59),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8),
        )
        for i, t in zip((0.16, 0.84), (source, target)):
            ax.text(
                i,
                0.59,
                t,
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=DARK,
            )
    ax.text(
        0.5,
        0.32,
        "Cue role " + str(role[0] + 1) + " → response role " + str(role[1] + 1),
        ha="center",
        fontsize=9,
        color=color,
    )
    ax.text(0.5, 0.09, tail, ha="center", fontsize=8.5, color=GREY)


def evidence():
    for m, cs in read("networks/cases").items():
        c = cs[0]
        f, axs = figaxes(2, 2, w=9.6, h=4.3)
        for j, e in enumerate(c["examples"]):
            cc = Q if j == 0 else P
            a = axs[j * 2]
            b = axs[j * 2 + 1]
            top(a, "Observed · wording 1" if j == 0 else "Observed · wording 1")
            top(
                b,
                "Withheld · same-sign prediction"
                if j == 0
                else "Withheld · reversed prediction",
            )
            dyad(
                a,
                *e["source"],
                e["source_roles"],
                "AB "
                + format(e["source_ab"], ".4g")
                + "     BA "
                + format(e["source_ba"], ".4g"),
                cc,
            )
            dyad(
                b,
                *e["target"],
                e["target_roles"],
                "Forecast "
                + format(e["predicted_sqrt"], "+.4g")
                + "     measured "
                + format(e["actual_sqrt"], "+.4g"),
                cc,
            )
        save(f, "F_population_path_" + m)


def hierarchy():
    for m in MOD:
        z = np.load(OUT / "networks" / (m + "_plates.npz"))
        f, axs = figaxes(2, h=5)
        for ax, side, ttl in zip(
            axs, ("u", "v"), ("Source hierarchy", "Destination hierarchy")
        ):
            top(ax, ttl)
            ax.set_xlim(-0.25, 3.25)
            ax.set_ylim(-0.02, 1.02)
            ax.set_yticks([])
            ax.set_xticks(range(4), ["4 roles", "8 roles", "12 roles", "16 roles"])
            ax.set_xlabel("Nested population resolution")
            for sp in ("left", "bottom"):
                ax.spines[sp].set_visible(False)
            for j, (sm, lg) in enumerate(((4, 8), (8, 12), (12, 16))):
                a = z[f"hierarchy_{side}_{sm}_{lg}"]
                for ii in range(sm):
                    for jj in range(lg):
                        if a[ii, jj] > 0:
                            y1 = (ii + 0.5) / sm
                            y2 = (jj + 0.5) / lg
                            ax.plot(
                                [j, j + 1],
                                [y1, y2],
                                color=PALETTE[ii % len(PALETTE)],
                                lw=0.5 + 0.65 * a[ii, jj],
                                alpha=0.65,
                                solid_capstyle="round",
                            )
                ax.scatter(
                    [j] * sm,
                    [(v + 0.5) / sm for v in range(sm)],
                    s=15,
                    c=DARK,
                    zorder=3,
                )
            ax.scatter(
                [3] * 16, [(v + 0.5) / 16 for v in range(16)], s=15, c=DARK, zorder=3
            )
        save(f, "C_hierarchy_" + m)


def lag_graphs():
    for m in MOD:
        a = np.load(OUT / "networks" / (m + "_plates.npz"))
        z = np.load(OUT / "temporal" / (m + ".npz"))
        pos = a["layout"]
        keep = np.where(a["neutral_display_edges"])
        f, axs = figaxes(2, 2, w=9.4, h=6.4)
        for ax, j in zip(axs, (0, 3, 5, 7)):
            ax.set_aspect("equal")
            ax.set_xlim(-1.72, 1.72)
            ax.set_ylim(-1.22, 1.22)
            ax.axis("off")
            top(ax, "Lag " + str([0, 1, 2, 4, 8, 16, 32, 64][j]))
            d = z["fixed_nodes_signed"][j]
            for i, k in zip(*keep):
                val = d[i, k]
                mag = min(1, abs(val) / 0.06)
                con = Q if val >= 0 else P
                ax.annotate(
                    "",
                    xy=pos[k],
                    xytext=pos[i],
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=con,
                        lw=0.30 + mag * 1.6,
                        alpha=0.14 + mag * 0.72,
                        mutation_scale=3 + 4 * mag,
                        shrinkA=2.4,
                        shrinkB=3.2,
                        connectionstyle="arc3,rad=.09",
                    ),
                )
            ax.scatter(
                pos[:, 0],
                pos[:, 1],
                s=10,
                c=DARK,
                zorder=5,
                edgecolors="white",
                linewidths=0.4,
            )
            for w in ("banana", "key", "memory", "chef", "piano", "river"):
                i = WORDS.index(w)
                px, py = pos[i]
                ax.text(
                    px + 0.025,
                    py + 0.025,
                    w,
                    fontsize=6,
                    zorder=7,
                    path_effects=[pe.withStroke(linewidth=1.7, foreground="white")],
                )
        save(f, "H_lag_networks_" + m)


def support_diagram():
    estimates = read("mathematics")["models"]
    tones = ["#F4F5F2", "#B1C9D9", "#C06C39", "#277E79"]
    labels = ["Absent in both", "Observed only", "Withheld only", "Present in both"]
    f, axs = figaxes(2, w=8.1, h=3.6)
    for m, ax in zip(MOD, axs):
        row = estimates[m]["observer_support"][0]
        grid = np.asarray(row["support_codes"])
        n = grid.shape[0]
        ax.pcolormesh(np.arange(n+1)-.5, np.arange(n+1)-.5, grid,
                      shading="flat", cmap=colors.ListedColormap(tones), vmin=-.5, vmax=3.5,
                      edgecolors="white", linewidth=.32)
        ticks = [0, 3, 7, 11, 15]
        ax.set_xticks(ticks, [str(v+1) for v in ticks])
        ax.set_yticks(ticks, [str(v+1) for v in ticks])
        ax.set_xlabel("Response role")
        ax.set_ylabel("Cue role")
        ax.set_ylim(n-.5, -.5)
        ax.set_aspect("equal")
        top(ax, N[m] + " · first word split")
    f.legend([patches.Patch(facecolor=c) for c in tones], labels, loc="outside lower center",
             ncol=4, frameon=False, fontsize=8)
    save(f, "F_role_support")


def sample_efficiency():
    rows = read("efficiency_fresh")["rows"]
    f, axs = figaxes(2, w=8.8, h=3.2)
    for m, ax in zip(MOD, axs):
        for key, title, color in (("population", "Population transport", Q), ("word", "Word ridge", P)):
            cohort = sorted(
                (r for r in rows if r["model"] == m and r["method"] == key),
                key=lambda r: r["training_families"],
            )
            ns = [r["training_families"] for r in cohort]
            mean = [r["accuracy"]["mean"] for r in cohort]
            lo = [r["accuracy"]["lo"] for r in cohort]
            hi = [r["accuracy"]["hi"] for r in cohort]
            ax.fill_between(ns, lo, hi, color=color, alpha=0.13, linewidth=0)
            curve(ax, ns, mean, m + "-training-size-" + key,
                  label=title, color=color, marker="o", markersize=4)
        chance(ax)
        ax.set_ylim(0.35, 1.01)
        ax.set_xticks(ns)
        ax.set_xlabel("Training families")
        ax.set_ylabel("Fresh family order accuracy")
        top(ax, N[m])
        clean(ax)
    legend(axs[0], loc="upper left")
    save(f, "E_sample_efficiency")


def run():
    support_diagram()
    sample_efficiency()
    evidence()
    hierarchy()
    lag_graphs()
