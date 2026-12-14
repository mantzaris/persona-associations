"""Publish compatible differences for each individual measured cue on a common event registry."""

from .common import *
from .cohort import Family
from .theory import measures


def build():
    panel = read(OUT / "panel.json")["words"]
    rows = []
    for model in ("qwen", "phi", "nemo"):

        def add(
            scope,
            fid,
            arm_a,
            arm_b,
            r,
            lag,
            ai,
            pr,
            suffix,
            cues,
            width,
            p,
            q,
            b,
            c,
            natural,
            split="evaluation",
        ):
            z = measures(p, q, b, c)
            tolerance = 3e-12
            for lower, refined, upper in (("tv", "prefix_tv", "upper"), ("H2", "prefix_H2", "H2_upper")):
                middle = z.get(refined, z[lower])
                assert torch.all(z[lower] <= middle + tolerance) and torch.all(
                    middle <= z[upper] + tolerance
                )
                assert torch.all(z[lower] >= -tolerance) and torch.all(z[upper] <= 1 + tolerance)
            assert torch.all(z["R"] <= z["tv"] + tolerance)
            values = {k: v.tolist() for k, v in z.items()}
            rp = (1 - p.sum(-1)).tolist()
            rq = (1 - q.sum(-1)).tolist()
            for j, cue in enumerate(cues):
                rows.append(
                    dict(
                        model=model,
                        split=split,
                        family=fid,
                        instrument=scope,
                        arm_A=arm_a,
                        arm_B=arm_b,
                        wording=r,
                        lag=lag,
                        anchor=ai,
                        prompt=pr,
                        suffix=suffix,
                        cue=cue,
                        named_events=width[j],
                        natural_pair=natural,
                        mass_A=values["mass_p"][j],
                        mass_B=values["mass_q"][j],
                        residual_A=rp[j],
                        residual_B=rq[j],
                        R=values["R"][j],
                        TV_lower=values["tv"][j],
                        TV_lower_prefix=values["prefix_tv"][j] if b is not None else None,
                        TV_upper=values["upper"][j],
                        H2_lower=values["H2"][j],
                        H2_lower_prefix=values["prefix_H2"][j] if b is not None else None,
                        H2_upper=values["H2_upper"][j],
                    )
                )

        pairs = {
            "AB": ("BA", "random", "neutral"),
            "within0": ("within1",),
            "pureAB": ("pureBA",),
            "aloneA": ("aloneB", "sameA"),
            "shortAB": ("shortBA",),
            "repeatAB": ("repeatBA",),
            "cycleAB": ("cycleBA",),
            "neutral": ("empty",),
        }
        for split in ("development", "validation", "evaluation"):
            for f in families(split, model):
                g = Family(model, f)
                for key, i in g.lookup.items():
                    arm, r, lag, ai, pr, suffix = key
                    for other in pairs.get(arm, ()):
                        to = (other, r, 0 if other == "empty" else lag, ai, pr, suffix)
                        if to not in g.lookup:
                            continue
                        j = g.lookup[to]
                        natural = all(g.meta["rows"][k]["factual"]["exact"] for k in (i, j))
                        p = g.arrays["p"]
                        b = g.arrays["bins"]
                        add(
                            "core",
                            f["id"],
                            arm,
                            other,
                            r,
                            lag,
                            ai,
                            pr,
                            suffix,
                            CFG["core"],
                            [len(panel[c]) for c in CFG["core"]],
                            p[i],
                            p[j],
                            b[i],
                            b[j],
                            natural,
                            split,
                        )
        for mode in ("squares", "examples"):
            for pa in sorted((OUT / mode / model).glob("*_AB.json")):
                pb = pa.with_name(pa.name.replace("_AB.json", "_BA.json"))
                ma, mb = read(pa), read(pb)
                a = load_arrays(pa.with_suffix(".npz"))
                b = load_arrays(pb.with_suffix(".npz"))
                fid = pa.stem.split("_")[0]
                ix = int(fid[1:])
                r = ma.get("r", int(pa.stem.split("_")[-2]))
                lag = ma.get("lag", 8)
                cues = ma["nodes"] if mode == "squares" else ma["cues"]
                width = [len(cues)] * len(cues) if mode == "squares" else [len(x) for x in ma["words"]]
                add(
                    mode,
                    fid,
                    "AB",
                    "BA",
                    r,
                    lag,
                    ix % 2,
                    ix // 2 % 2,
                    "standard",
                    cues,
                    width,
                    a["p"],
                    b["p"],
                    a["bins"],
                    b["bins"],
                    ma["factual"]["exact"] and mb["factual"]["exact"],
                )
        for pa in sorted((OUT / "dictionary_recheck" / model).glob("*_AB.json")):
            pb = pa.with_name(pa.name.replace("_AB.json", "_BA.json"))
            ma, mb = read(pa), read(pb)
            a = load_arrays(pa.with_suffix(".npz"))
            b = load_arrays(pb.with_suffix(".npz"))
            fid = ma["family"]
            ix = int(fid[1:])
            natural = ma["factual"]["exact"] and mb["factual"]["exact"]
            add(
                "original_dictionary",
                fid,
                "AB",
                "BA",
                0,
                8,
                ix % 2,
                ix // 2 % 2,
                "standard",
                ma["full_cues"],
                [len(ma["full_terms"])] * len(ma["full_cues"]),
                a["full"],
                b["full"],
                a["full_bins"],
                b["full_bins"],
                natural,
            )
            for j, cue in enumerate(ma["cues"]):
                wa, wb = ma["words"][j], mb["words"][j]
                common = sorted(set(wa) & set(wb))
                ia, ib = [wa.index(w) for w in common], [wb.index(w) for w in common]
                x, y = a[f"c{j}"][ia][None], b[f"c{j}"][ib][None]
                tail_a = (a[f"root{j}"] - a[f"parts{j}"][ia].sum(0))[None]
                tail_b = (b[f"root{j}"] - b[f"parts{j}"][ib].sum(0))[None]
                add(
                    "adaptive_intersection",
                    fid,
                    "AB",
                    "BA",
                    0,
                    8,
                    ix % 2,
                    ix // 2 % 2,
                    "standard",
                    [cue],
                    [len(common)],
                    x,
                    y,
                    tail_a,
                    tail_b,
                    natural,
                )
        for pa in sorted((OUT / "access" / model).glob("F*.json")):
            ma = read(pa)
            a = load_arrays(pa.with_suffix(".npz"))
            fid = ma["family"]
            ix = int(fid[1:])
            cues = ma["cues"]
            width = [len(v) for v in ma["words"]]
            full = all(z["answer"]["exact"] for z in ma["rows"] if z["method"] == "full")
            for key in sorted(a):
                if key.endswith("_p"):
                    name = key[:-2]
                    bp = a[name + "_bins"]
                    natural = all(z["answer"]["exact"] for z in ma["rows"] if z["method"] == name)
                elif key.startswith("patch_"):
                    name = key
                    bp = None
                    natural = full
                else:
                    continue
                x, y = a[key]
                add(
                    "access_" + name,
                    fid,
                    "AB",
                    "BA",
                    0,
                    8,
                    ix % 2,
                    ix // 2 % 2,
                    "standard",
                    cues,
                    width,
                    x,
                    y,
                    None if bp is None else bp[0],
                    None if bp is None else bp[1],
                    natural,
                )
    dump_gz(OUT / "cue_distribution_bounds.csv.gz", rows)
    return len(rows)
