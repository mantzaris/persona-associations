"""Family-level recovery, information, geometry and robustness on frozen instruments."""

from collections import defaultdict
from itertools import combinations
import math
from .common import *
from .design import CFG, PRIMARY, ALL
from .cohort import Family
from .calibration import text_data
from .decoding import evaluate, unit, bit_interval, fano
from .inference import summary, geometry


def accuracy(m):
    return (m.sign() + 1) / 2


def metric_rdms(p, index, communities, baseline):
    law = coarsen(p)
    a = law.unsqueeze(2)
    b = law.unsqueeze(1)
    mid = (a + b) / 2
    js = (
        torch.special.xlogy(a, a)
        - torch.special.xlogy(a, mid)
        + torch.special.xlogy(b, b)
        - torch.special.xlogy(b, mid)
    ).sum(-1).mean(-1) / 2
    valid = torch.cat(
        (baseline > 0, torch.ones_like(baseline[:, :1], dtype=torch.bool)), -1
    )
    l = law.clamp_min(1e-12).log()
    clr = (l - (l * valid).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True)) * valid
    names = len(communities)
    rect = torch.zeros(*p.shape[:-1], names, device=GPU, dtype=p.dtype).scatter_add_(
        -1, index.expand_as(p), p
    )
    grouped = torch.zeros(
        *p.shape[:-1], len(CORE), device=GPU, dtype=p.dtype
    ).scatter_add_(-1, communities.expand_as(rect), rect)
    spec = torch.linalg.svdvals(rect)
    v = (law - coarsen(baseline)).flatten(-2)
    norms = torch.nn.functional.normalize(v, dim=-1)
    return dict(
        H2=rdm(p),
        TV=(a - b).abs().sum(-1).mean(-1) / 2,
        JS=js,
        absolute=(a[..., :-1] - b[..., :-1]).abs().sum(-1).mean(-1),
        CLR=((clr.unsqueeze(2) - clr.unsqueeze(1)).square().sum(-1) / valid.sum(-1))
        .mean(-1)
        .sqrt(),
        cosine=1 - norms @ norms.transpose(-2, -1),
        weighted_jaccard=1
        - (torch.minimum(a, b).sum(-1) / torch.maximum(a, b).sum(-1)).mean(-1),
        spectral=(spec.unsqueeze(2) - spec.unsqueeze(1)).square().mean(-1).sqrt(),
        community=rdm(grouped),
    )


def votes():
    pairs = [
        {x["key"]: int(x["yes"]) for x in read_rows(DATA / f"review_{who}.csv")}
        for who in ("qwen", "phi", "adjudicate")
    ]
    a, b, c = pairs
    return {k: (a[k] if a[k] == b[k] else c[k]) for k in a}, dict(
        judgments=len(a), disagreements=len(c)
    )


def getrows(model, g, fit, meta, text, ix, judged):
    f = g.f
    fid = f["id"]
    i = f["index"]
    p = g.get()
    pair = p[:, :2]
    ex = decomposition(pair)
    v = ex.sum(-1)
    m = v.sum()
    named = ex[:, :-1].sum()
    res = ex[:, -1].sum()
    law = coarsen(p)
    vabs = v.abs().sum()
    b = g.get("bins")[:, :2]
    tail = bounds(pair, b)
    single = bounds(pair, b.sum(-1, keepdim=True))
    refined = (b[:, 0].clamp_min(0).sqrt() - b[:, 1].clamp_min(0).sqrt()).prod(
        0
    ).sum() / len(CORE) + named
    tm = [z for z in meta["terms"] if z["family"] == fid and z["r"] < 2]
    over = set().union(*(z["overlap"] for z in tm))
    strict = [
        j for j, c in enumerate(CORE) if c not in over and not judged[f"{fid}/cue/{c}"]
    ]
    far = (
        (text["cue_similarity"][i, :6] <= fit["threshold"]).nonzero().flatten().tolist()
    )
    fidelity = all(
        judged[f"{fid}/fidelity/{r}/{s}/{j}"]
        for r in (0, 1)
        for s in (0, 1)
        for j in range(3)
    )
    measured = (
        torch.arange(p.shape[-1], device=GPU)[None, :]
        < tensor([len(menu) for menu in g.meta["menus"]], torch.long)[:, None]
    )
    vals = dict(
        model=model,
        family=fid,
        topic=" / ".join(f["topics"]),
        natural=g.eligible(),
        margin=float(m),
        correct=float(accuracy(m)),
        positive=float(ex.clamp_min(0).sum()),
        negative=float(ex.clamp_max(0).sum()),
        named=float(named),
        residual=float(res),
        named_accuracy=float(accuracy(named)),
        refined_margin=float(refined),
        prefix_lower=float(tail[0]),
        prefix_upper=float(tail[1]),
        single_lower=float(single[0]),
        single_upper=float(single[1]),
        effective_cues=float(vabs.square() / v.square().sum()) if vabs else None,
        dominant=CORE[int(v.abs().argmax())],
        largest_share=float(v.abs().max() / vabs) if vabs else None,
        cancellation=float(1 - m.abs() / vabs) if vabs else None,
        all_one_deletions=bool(((m - v).sign() == m.sign()).all()),
        all_edge_deletions=bool(((m - ex).sign() == m.sign()).all()),
        drop_abs_largest=float(accuracy(m - v[v.abs().argmax()])),
        generic_correct=float(accuracy(decomposition(p[:, 2:]).sum())),
        TV=float((law[:, 0] - law[:, 1]).abs().sum(-1).mean() / 2),
        named_leader_unchanged=float(
            (pair[:, 0].argmax(-1) == pair[:, 1].argmax(-1)).double().mean()
        ),
        edge_correlation=float(
            corr(
                (pair[0, 0] - pair[0, 1])[measured], (pair[1, 0] - pair[1, 1])[measured]
            )
        ),
        rdm_r=float(corr(*upper(rdm(p)))),
        strict_cues=len(strict),
        strict_accuracy=float(accuracy(v[strict].sum())) if strict else None,
        lexically_distant_accuracy=float(
            accuracy(v[[j for j, c in enumerate(CORE) if c not in over]].sum())
        )
        if len(set(CORE) - over) > 0
        else None,
        embedding_distant_accuracy=float(accuracy(v[far].sum())) if far else None,
        faithful=fidelity,
        topic_similarity=float(text["topic_similarity"][i]),
        same_domain=f["domains"][0] == f["domains"][1],
        min_confidence=min(
            g.meta["rows"][j]["confidence"] for row in g.indices() for j in row
        ),
        max_word_error=fit["precision"]["batch_cache_max"],
        above_margin_error=bool(m.abs() > fit["precision"]["margin_error"]),
    )
    signed = (v * m.sign()).clamp_min(0).sort(descending=True).values
    vals["guaranteed_cue_deletions"] = (
        int((signed.cumsum(0)[:-1] < m.abs()).sum()) if m else 0
    )
    for j in range(1, len(CORE)):
        vals[f"drop_{j}"] = float(
            accuracy(m - v[v.abs().argsort(descending=True)[:j]].sum())
        )
    for name in (
        "bag",
        "recent",
        "lexical",
        "semantic",
        "semantic_mean",
        "position",
        "adjacency",
        "topic_transitions",
    ):
        z = torch.stack(
            [torch.stack([text[name][ix[fid, r, a]] for a in PRIMARY]) for r in (0, 1)]
        )
        dr = (z.unsqueeze(2) - z.unsqueeze(1)).square().sum(-1)
        dr = torch.where(dr.abs() < 1e-15, 0.0, dr)
        vec = z[:, 0] - z[:, 1]
        tmarg = (vec[0] * vec[1]).sum()
        vals["text_match_" + name] = float(
            accuracy(torch.where(tmarg.abs() < 1e-14, 0.0, tmarg))
        )
        vals["text_geometry_" + name] = float(corr(*upper(dr)))
    d = law[:, :2].sqrt()
    dy = (d[:, 0] - d[:, 1]).flatten(1)
    feat = torch.stack(
        [
            text["predictor"][ix[fid, r, "AB"]] - text["predictor"][ix[fid, r, "BA"]]
            for r in (0, 1)
        ]
    )
    predicted = feat / fit["scale"] @ fit["coef"]
    rem = dy - predicted
    vals.update(
        residualized_accuracy=float(accuracy(rem[0] @ rem[1])),
        predicted_accuracy=float(accuracy(predicted[0] @ predicted[1])),
        predicted_mse=float(rem.square().mean()),
        zero_mse=float(dy.square().mean()),
    )
    for key, dist in metric_rdms(
        p, fit["rect"], fit["communities"], fit["baseline"]
    ).items():
        vals["geometry_" + key] = float(corr(*upper(dist)))
    cues = []
    edges = []
    for j, c in enumerate(CORE):
        cues.append(
            dict(
                model=model,
                family=fid,
                natural=g.eligible(),
                cue=c,
                contribution=float(v[j]),
                alone=float(accuracy(v[j])),
                leave_one=float(accuracy(m - v[j])),
                residual=float(ex[j, -1]),
                strict=j in strict,
                cue_similarity=float(text["cue_similarity"][i, j]),
            )
        )
        for w, k in zip(
            g.meta["menus"][j] + ["<other>"],
            list(range(len(g.meta["menus"][j]))) + [-1],
        ):
            z = law[:, :2, j, k]
            edges.append(
                dict(
                    model=model,
                    family=fid,
                    cue=c,
                    response=w,
                    AB1=float(z[0, 0]),
                    BA1=float(z[0, 1]),
                    AB2=float(z[1, 0]),
                    BA2=float(z[1, 1]),
                    contribution=float(ex[j, k]),
                    leave_edge=float(m - ex[j, k]),
                )
            )
    return vals, cues, edges


def collect():
    fs = [f for f in read(DATA / "families.json") if f["split"] == "evaluation"]
    fits = load_arrays(OUT / "calibration/weights.npz")
    cal = read(OUT / "calibration/fit.json")
    text, ix = text_data()
    meta = read(OUT / "text/features.json")
    judged, review = votes()
    families = []
    cues = []
    edges = []
    matches = []
    interventions = []
    geometric = {}
    cross = []
    rdms = []
    exclusions = []
    curve = []
    selection = read(OUT / "battery/selection.json")
    for model in ("qwen", "phi"):
        fit = {
            k: fits[model + "_" + k]
            for k in ("scale", "coef", "rect", "communities", "baseline", "schedule")
        }
        fit.update(
            threshold=cal[model]["distant_threshold"], precision=cal[model]["precision"]
        )
        zs = []
        geofs = []
        temp = cal[model]["temperature"]
        for f in fs:
            g = Family(model, f)
            fid = f["id"]
            i = f["index"]
            j = i - 16
            for cell in g.meta["rows"]:
                if not cell["exact"]:
                    exclusions.append(
                        dict(
                            model=model,
                            family=fid,
                            call=str(cell["call"]),
                            generated=cell["text"],
                            ids=str(cell["natural"]),
                            expected=str(cell["canonical"]),
                        )
                    )
            row, cu, edge = getrows(model, g, fit, meta, text, ix, judged)
            families.append(row)
            cues += cu
            edges += edge
            ds = upper(rdm(g.get()))
            rdms.append(
                dict(
                    model=model,
                    family=fid,
                    natural=g.eligible(),
                    writer1=ds[0].tolist(),
                    writer2=ds[1].tolist(),
                )
            )
            if g.eligible():
                zs.append(unit(ds) - fit["schedule"])
                geofs.append(f)

            def add(kind, a, b, eligible, **extra):
                sc = evaluate(a, b, i * 197 + len(a), temp)
                matches.append(
                    dict(
                        model=model,
                        family=fid,
                        kind=kind,
                        natural=eligible,
                        **sc,
                        **extra,
                    )
                )

            for k in (2, 4, 8):
                if k == 8 and j >= CFG["k8_families"]:
                    continue
                arms = ALL[:k]
                p = g.get(arms=arms)
                add("core", *p, g.eligible(arms=arms))
            if j < CFG["writer3_families"]:
                alt = (1, 2) if model == "qwen" else (0, 2)
                add("independent_writers", *g.get(rs=alt), g.eligible(rs=alt))
            if j < CFG["control_families"]:
                for name, kw in [
                    ("other_anchor", dict(ai=1 - i % 2)),
                    ("other_prompt", dict(pr=1 - (i // 2) % 2)),
                ]:
                    p = g.get(**kw)
                    add(name, *p, g.eligible(**kw))
                    row[name + "_margin"] = float(decomposition(p[:, :2]).sum())
                for s in ("long", "related", "literary"):
                    kw = dict(arms=PRIMARY[:2], suffix=s)
                    p = g.get(**kw)
                    add(s, *p, g.eligible(**kw))
                neutral = g.get(arms=("neutral",), rs=(0,))[0, 0]
                p = g.get()
                row["neutral_H2"] = float(
                    (
                        (coarsen(p).sqrt() - coarsen(neutral).sqrt()).square().sum(-1)
                        / 2
                    ).mean()
                )
                add(
                    "identical_neutral",
                    neutral.expand(4, -1, -1),
                    neutral.expand(4, -1, -1),
                    g.eligible(arms=("neutral",), rs=(0,)),
                )
            if j < CFG["temporal_families"]:
                for t in CFG["lags"]:
                    p = g.get(lag=t)
                    eligible = g.eligible(lag=t)
                    e = decomposition(p[:, :2]).sum(-1)
                    add(
                        "lag",
                        *p,
                        eligible,
                        lag=t,
                        binary=float(accuracy(e.sum())),
                        margin=float(e.sum()),
                        generic=float(accuracy(decomposition(p[:, 2:]).sum())),
                        TV=float(
                            (coarsen(p[:, 0]) - coarsen(p[:, 1])).abs().sum(-1).mean()
                            / 2
                        ),
                        cue_products=e.tolist(),
                    )
                for s, t in ((0, 8), (8, 16), (8, 32)):
                    a = g.get(lag=s, rs=(0,))[0]
                    b = g.get(lag=t, rs=(1,))[0]
                    add(
                        f"crosslag_{s}_{t}",
                        a,
                        b,
                        g.eligible(lag=s, rs=(0,)) and g.eligible(lag=t, rs=(1,)),
                    )
            if j < CFG["expanded_families"]:
                cb = Family(model, f, "pool")
                p = cb.get(arms=PRIMARY[:2])
                e = decomposition(p).sum(-1)
                names = cb.meta["cues"]
                for typ, ranks in selection["rankings"].items():
                    ids = [names.index(c) for c in ranks if c in names]
                    for count in (1, 2, 4, 8, 16, 32, 64):
                        curve.append(
                            dict(
                                model=model,
                                family=fid,
                                natural=cb.eligible(arms=PRIMARY[:2]),
                                policy=typ,
                                n=count,
                                success=float(accuracy(e[ids[:count]].sum())),
                                margin=float(e[ids[:count]].sum() * len(e) / count),
                            )
                        )
                for n in (1, 2, 4, 8, 16, 32, 64):
                    add(
                        "expanded_" + str(n),
                        *p[:, :, :n],
                        cb.eligible(arms=PRIMARY[:2]),
                    )
            if j < CFG["access_families"]:
                base = OUT / f"access/{model}" / fid
                az = load_arrays(base.with_suffix(".npz"))
                am = read(base.with_suffix(".json"))
                for method, p in az.items():
                    if method == "hidden":
                        continue
                    aligned = all(
                        x["exact"] for x in am["rows"] if x["method"] == method
                    )
                    e = decomposition(p[:, :2])
                    margin = e.sum()
                    add("access_" + method, *p, aligned)
                    interventions.append(
                        dict(
                            model=model,
                            family=fid,
                            method=method,
                            natural=aligned,
                            margin=float(margin),
                            binary=float(accuracy(margin)),
                            TV=float(
                                (coarsen(p[:, 0]) - coarsen(p[:, 1]))
                                .abs()
                                .sum(-1)
                                .mean()
                                / 2
                            ),
                            rho=float(corr(*upper(rdm(p)))),
                            cue_products=e.sum(-1).tolist(),
                        )
                    )
                for l, layer in enumerate(am["layers"]):
                    for k, position in enumerate(am["positions"]):
                        z = az["hidden"][:, :, l, k].double()
                        d = (z[:, None] - z[:, :, None]).square().mean(-1)
                        margin = (z[0, 0] - z[0, 1]) @ (z[1, 0] - z[1, 1])
                        interventions.append(
                            dict(
                                model=model,
                                family=fid,
                                method="layer_" + str(layer) + "_" + position,
                                natural=g.eligible(),
                                margin=float(margin),
                                binary=float(accuracy(margin)),
                                TV=None,
                                rho=float(corr(*upper(d))),
                                cue_products=[],
                            )
                        )
        geometric[model] = geometry(torch.stack(zs), geofs)
    for f in fs:
        a, b = [Family(m, f) for m in ("qwen", "phi")]
        j = f["index"] - 16
        for ref, qry in ((a, b), (b, a)):
            for k in (2, 4, 8):
                if k == 8 and j >= CFG["k8_families"]:
                    continue
                kw = dict(arms=ALL[:k])
                pa, pb = ref.get(**kw)[0], qry.get(**kw)[1]
                matches.append(
                    dict(
                        model=ref.model + "-to-" + qry.model,
                        family=f["id"],
                        kind="architecture",
                        natural=ref.eligible(rs=(0,), **kw)
                        and qry.eligible(rs=(1,), **kw),
                        **evaluate(
                            pa, pb, 301 + f["index"], cal[ref.model]["temperature"]
                        ),
                    )
                )
        if a.eligible() and b.eligible():
            p, q = a.get(), b.get()
            x, y = [decomposition(z[:, :2]).sum() for z in (p, q)]
            measured = (
                torch.arange(p.shape[-1], device=GPU)[None, :]
                < tensor([len(menu) for menu in a.meta["menus"]], torch.long)[:, None]
            )
            ep, eq = [(arr[:, 0] - arr[:, 1]).mean(0)[measured] for arr in (p, q)]
            cross.append(
                dict(
                    family=f["id"],
                    perturbation_r=float(corr(ep, eq)),
                    qwen=float(x),
                    phi=float(y),
                    same=bool(x.sign() == y.sign()),
                    rdm_agreement=float(
                        corr(upper(rdm(p)).mean(0), upper(rdm(q)).mean(0))
                    ),
                )
            )
    for f in fs[: CFG["nemo_families"]]:
        g = Family("nemo", f)
        for k in (2, 4, 8) if f["index"] < 20 else (2, 4):
            kw = dict(arms=ALL[:k])
            matches.append(
                dict(
                    model="nemo",
                    family=f["id"],
                    kind="core",
                    natural=g.eligible(**kw),
                    **evaluate(*g.get(**kw), f["index"], cal["qwen"]["temperature"]),
                )
            )
    return locals()


def run(args, device):
    z = collect()
    for k in ("families", "cues", "curve", "cross", "exclusions"):
        write_rows(OUT / "tables" / (k + ".csv"), z[k])
    dump_gz(OUT / "tables/edges.csv.gz", z["edges"])
    for k in ("matches", "interventions", "rdms"):
        put(OUT / "tables" / (k + ".json"), z[k])
    summary_by = {}
    table = z["matches"]
    for model, kind, k, lag in sorted(
        {(r["model"], r["kind"], r["k"], r.get("lag", -1)) for r in table}
    ):
        rows = [
            r
            for r in table
            if (r["model"], r["kind"], r["k"], r.get("lag", -1))
            == (model, kind, k, lag)
        ]
        for group in ("natural", "supplied"):
            rr = [r for r in rows if group == "supplied" or r["natural"]]
            if not rr:
                continue
            keys = (
                [
                    "D1",
                    "D2",
                    "D2_exact",
                    "D3",
                    "D3_exact",
                    "CE_bits",
                    "D2_ties",
                    "D3_ties",
                ]
                + (["geometry_r"] if k > 2 else [])
                + (["binary", "margin", "generic", "TV"] if kind == "lag" else [])
            )
            val = {v: summary([r[v] for r in rr]) for v in keys}
            val["D1_bits"] = bit_interval(val["D1"], k)
            val["D2_permutation_bits"] = bit_interval(
                val["D2_exact"], math.factorial(k)
            )
            ce = val["CE_bits"]
            val["decoder_bits"] = dict(
                estimate=math.log2(k) - ce["mean"],
                lo=math.log2(k) - ce["hi"],
                hi=math.log2(k) - ce["lo"],
            )
            summary_by[f"{model}/{kind}/{k}/{lag}/{group}"] = val
    results = {}
    for m in ("qwen", "phi"):
        rows = [r for r in z["families"] if r["model"] == m and r["natural"]]
        keys = [
            "generic_correct",
            "residualized_accuracy",
            "predicted_accuracy",
            "predicted_mse",
            "zero_mse",
            "strict_accuracy",
            "lexically_distant_accuracy",
            "embedding_distant_accuracy",
            "effective_cues",
            "largest_share",
            "drop_abs_largest",
            "all_one_deletions",
            "named_accuracy",
            "TV",
            "rdm_r",
            "edge_correlation",
            "named_leader_unchanged",
            "cancellation",
            "above_margin_error",
        ]
        results[m] = {
            k: summary([r[k] for r in rows if r[k] is not None]) for k in keys
        }
        for key, sub in (
            ("faithful", [r for r in rows if r["faithful"]]),
            ("fully_distant", [r for r in rows if r["strict_cues"] == 6]),
            ("same_domain", [r for r in rows if r["same_domain"]]),
            ("distinct_domain", [r for r in rows if not r["same_domain"]]),
        ):
            results[m][key] = summary([r["correct"] for r in sub])
        results[m]["certified_positive"] = sum(r["prefix_lower"] > 0 for r in rows)
        results[m]["certified_negative"] = sum(r["prefix_upper"] < 0 for r in rows)
    cross = z["cross"]
    a = tensor([r["qwen"] for r in cross])
    b = tensor([r["phi"] for r in cross])
    idx = torch.arange(len(a), device=GPU)
    loo = torch.stack([corr(a[idx != j], b[idx != j]) for j in range(len(a))])
    put(
        OUT / "secondary.json",
        dict(
            families=results,
            review=z["review"],
            schedule_residual=z["geometric"],
            cross=dict(
                n=len(a),
                margin_correlation=float(corr(a, b)),
                loo=[float(loo.min()), float(loo.max())],
                agreement=summary([r["same"] for r in cross]),
                rdm=summary([r["rdm_agreement"] for r in cross]),
                edge=summary([r["perturbation_r"] for r in cross]),
            ),
            decoders=summary_by,
        ),
    )
