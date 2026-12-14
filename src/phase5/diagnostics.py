"""Additional cue selection policies, empirical contributions and information complementarity."""

import math
from .cohort import Family
from .design import CFG, PRIMARY
from .common import *
from .inference import summary
from .decoding import fano


def run(args, device):
    info = read(OUT / "battery/properties.json")
    selection = read(OUT / "battery/selection.json")
    fs = read(DATA / "families.json")[16 : 16 + CFG["expanded_families"]]
    pan = selection["cues"]
    ii = [info["names"].index(c) for c in pan]
    fe = load_arrays(OUT / "text/features.npz")["cue_similarity"][
        :, [j + 6 for j in ii]
    ]
    terms = read(OUT / "text/features.json")["terms"]
    overlaps = {
        f["id"]: set().union(
            *(v["overlap"] for v in terms if v["family"] == f["id"] and v["r"] < 2)
        )
        for f in fs
    }
    cases = []
    profiles = []
    summary_rows = []
    bitrows = []
    results = {}
    for m in ("qwen", "phi"):
        props = {k: tensor(vals)[ii] for k, vals in info["models"][m].items()}
        top = props["entropy"]
        static = {
            k: props[k].argsort(descending=True)
            for k in (
                "degree",
                "betweenness",
                "participation",
                "entropy",
                "development_contribution",
            )
        }
        static["middle_entropy"] = (top - top.median()).abs().argsort()
        static["low_entropy"] = top.argsort()
        static["other_model"] = tensor(
            info["models"]["phi" if m == "qwen" else "qwen"]["development_contribution"]
        )[ii].argsort(descending=True)
        mats = []
        named = []
        eligible = []
        for f in fs:
            g = Family(m, f, "pool")
            p = g.get(arms=PRIMARY[:2])
            e = decomposition(p)
            v = e.sum(-1) * len(pan)
            fid = f["id"]
            natural = g.eligible(arms=PRIMARY[:2])
            eligible.append(natural)
            mats.append(v)
            named.append(e[:, :-1].sum(-1) * len(pan))
            rank = dict(
                **static,
                distant=fe[f["index"]].argsort(),
                random=torch.randperm(len(v), device=GPU, generator=rng(663)),
            )
            rank["no_lexical_overlap"] = tensor(
                [j for j, c in enumerate(pan) if c not in overlaps[fid]], torch.long
            )
            for name, idx in rank.items():
                for n in (1, 2, 4, 8, 16, 32, 64):
                    if n > len(idx):
                        continue
                    score = v[idx[:n]].mean()
                    cases.append(
                        dict(
                            model=m,
                            family=fid,
                            natural=natural,
                            policy=name,
                            n=n,
                            correct=float((score.sign() + 1) / 2),
                            margin=float(score),
                        )
                    )
        mat = torch.stack(mats)[eligible]
        named = torch.stack(named)[eligible]
        single = ((mat.sign() + 1) / 2).mean(0)
        effect = mat.mean(0)
        pooled = mat.sum(1)
        for j, c in enumerate(pan):
            profiles.append(
                dict(
                    model=m,
                    cue=c,
                    mean_signed=float(effect[j]),
                    accuracy=float(single[j]),
                    **{k: float(v[j]) for k, v in props.items()},
                )
            )
        results[m] = {
            k: dict(
                contribution_corr=float(corr(v, effect)),
                accuracy_corr=float(corr(v, single)),
            )
            for k, v in props.items()
        }
        for label, v in (
            ("all", pooled),
            ("named_only", named.sum(1)),
            ("best_development", mat[:, static["development_contribution"][0]]),
            (
                "without_best_development",
                mat[:, static["development_contribution"][1:]].sum(1),
            ),
        ):
            a = summary((v.sign() + 1) / 2)
            from .decoding import bit_interval

            bitrows.append(
                dict(
                    model=m,
                    subset=label,
                    **bit_interval(a, 2),
                    n=a["n"],
                    accuracy=a["mean"],
                )
            )
        # Pairwise improvement over better single-cue accuracy, reported for development-fixed top 8.
        ids = static["development_contribution"][:8]
        for ai, j in enumerate(ids):
            for k in ids[ai + 1 :]:
                val = ((mat[:, j] + mat[:, k]).sign() + 1) / 2
                better = torch.maximum(single[j], single[k])
                summary_rows.append(
                    dict(
                        model=m,
                        cue1=pan[j],
                        cue2=pan[k],
                        pair_accuracy=float(val.mean()),
                        better_single=float(better),
                        gain=float(val.mean() - better),
                    )
                )
    write_rows(OUT / "tables/cue_policies.csv", cases)
    write_rows(OUT / "tables/cue_profile.csv", profiles)
    write_rows(OUT / "tables/cue_combinations.csv", summary_rows)
    write_rows(OUT / "tables/cue_bits.csv", bitrows)
    put(OUT / "cue_properties.json", results)
