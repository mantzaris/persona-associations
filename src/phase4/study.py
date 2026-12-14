"""Frozen calibration, complete-family primary endpoints and held-out forecasts."""

import itertools
from .common import *
from .design import LAGS, PRIMARY, schedules
from .cohort import Family, time_data, history_features
from .statistics import stat, holm, cosine, corr, coarsen, h2, matching, power
from .theory import measures, topk
from . import forecasts

MODELS = ("qwen", "phi", "nemo")


def getgroup(m, split):
    return [Family(m, f) for f in families(split, m)]


def metric_floor(m):
    dtype = "bf16" if m == "nemo" else "fp32"
    dest = OUT / "precision" / f"{m}_{dtype}"
    a = load_arrays(dest.with_suffix(".npz"))
    meta = read(dest.with_suffix(".json"))
    p = a["packed_p"]
    q = a["individual_p"]
    errors = (p - q).abs()
    ref = (
        tensor([0.0])
        if not meta["direct"]
        else torch.cat(
            [
                (a["direct"][i] - p[row["row"], row["cue"], :2]).abs()
                for i, row in enumerate(meta["direct"])
            ]
        )
    )
    ap = p.reshape(-1, 4, *p.shape[1:])
    aq = q.reshape_as(ap)
    metrics = {}
    orient = {}
    for lab, func in (
        ("tv", lambda x, y: measures(x, y)["tv"].mean(-1)),
        ("R", lambda x, y: measures(x, y)["R"].mean(-1)),
        ("H2", lambda x, y: measures(x, y)["H2"].mean(-1)),
    ):
        d = [func(z[:, 0], z[:, 1]) - func(z[:, 2], z[:, 3]) for z in (ap, aq)]
        metrics[lab] = float((d[0] - d[1]).abs().max())
    rep = float((a["repeat_p"][0] - p[0]).abs().max())
    maxedge = max(float(errors.max()), float(ref.max()), rep)
    eps = max(1e-8, metrics["tv"], 2 * p.shape[-1] * maxedge)
    result = dict(
        precision=dtype,
        fp32_available=m != "nemo",
        rows=len(p),
        per_edge_p95=float(errors.quantile(0.95)),
        per_edge_max=maxedge,
        sparse_direct_p95=float(ref.quantile(0.95)),
        sparse_direct_max=float(ref.max()),
        repeat_max=rep,
        pair_control_contrast_error=metrics,
        allowance=eps,
        rule="maximum of 1e-8, empirical TV contrast error and twice panel width times the largest calibrated per-edge error",
    )
    if m != "nemo":
        bf = load_arrays(OUT / "precision" / f"{m}_bf16.npz")["packed_p"]
        z = bf.reshape_as(ap)
        delta = ap[:, 0] - ap[:, 1]
        test = z[:, 0] - z[:, 1]
        floor = delta.abs() > maxedge
        result["BF16_relative_to_FP32"] = dict(
            absolute_p95=float((p - bf).abs().quantile(0.95)),
            absolute_max=float((p - bf).abs().max()),
            signed_agreement_above_floor=float(
                (delta[floor].sign() == test[floor].sign()).double().mean()
            ),
            blocked_TV_FP32=float(measures(ap[:, 0], ap[:, 1])["tv"].mean()),
            blocked_TV_BF16=float(measures(z[:, 0], z[:, 1])["tv"].mean()),
        )
    return result


def indexing(panel, group):
    menus = [panel["words"][c] for c in CFG["core"]]
    names = sorted(set(w for v in menus for w in v))
    width = group[0].arrays["p"].shape[-1]
    ids = tensor([[names.index(w) for w in v] + [0] * (width - len(v)) for v in menus], torch.long)

    def rectangular(p):
        return torch.zeros(len(menus), len(names), device=GPU, dtype=torch.double).scatter_add_(
            1, ids, p
        )

    means = torch.stack([rectangular(g.get(a, r)) for g in group for r in (0, 1) for a in PRIMARY]).mean(
        0
    )
    communities = means.argmax(0)
    return names, ids, communities


def calibrate(args, device):
    text = history_features()
    panel = read(OUT / "panel.json")
    info = {}
    for m in MODELS:
        dev = getgroup(m, "development")
        val = getgroup(m, "validation")
        precision = metric_floor(m)
        names, index, community = indexing(panel, dev)
        bycue = torch.stack(
            [
                torch.stack(
                    [
                        measures(g.get("AB", r), g.get("BA", r))["tv"]
                        - measures(g.get("within0", r), g.get("within1", r))["tv"]
                        for r in (0, 1)
                    ]
                ).mean(0)
                for g in dev
            ]
        ).mean(0)
        dev_excess = torch.stack(
            [
                torch.stack(
                    [
                        measures(g.get("AB", r), g.get("BA", r))["tv"].mean()
                        - measures(g.get("within0", r), g.get("within1", r))["tv"].mean()
                        for r in (0, 1)
                    ]
                ).mean()
                for g in dev
            ]
        )
        eval_f = families("evaluation", m)
        planned = sum(len(schedules(f, m)) for f in eval_f)
        sec_per = tensor([g.meta["seconds"] / len(g.meta["rows"]) for g in dev]).quantile(0.5)
        projection = dict(
            eligible_count_assumed=len(eval_f),
            number_of_histories=planned,
            projected_device_minutes=float(sec_per * planned / 60),
            development_family_excess_sd=float(dev_excess.std()),
            nominal_mean_95pct_half_width=float(1.96 * dev_excess.std() / len(eval_f) ** 0.5),
        )
        tr = time_data(dev, text)
        va = time_data(val, text)
        assert tr is not None and va is not None and len(tr["ids"]) >= 2
        fits, state = forecasts.select(tr, va)
        checkpoint(OUT / "fits" / (m + ".npz"), **fits)
        info[m] = dict(
            precision=precision,
            feasibility=projection,
            development=len(dev),
            validation=len(val),
            dev_exact=sum(g.eligible() for g in dev),
            val_exact=sum(g.eligible() for g in val),
            forecast=state,
            sensitive_cues=[CFG["core"][j] for j in bycue.argsort(descending=True)[:2].tolist()],
            development_cue_excess=bycue.tolist(),
            words=names,
            word_community=community.tolist(),
            menu_indices=index.tolist(),
            median_development_seconds=float(tensor([g.meta["seconds"] for g in dev]).quantile(0.5)),
            peak_mib=max(g.meta["peak_mib"] for g in dev),
        )
    put(
        OUT / "calibration.json",
        dict(models=info, power=power(), reference_revision="56b10893d53c6f4ef80e48f322d5c1eeb6fe819c"),
    )
    print(
        "development and validation only",
        {
            m: (x["dev_exact"], x["val_exact"], x["precision"]["allowance"], x["forecast"]["selected"])
            for m, x in info.items()
        },
    )


def rect(p, info):
    ix = tensor(info["menu_indices"], torch.long)
    return torch.zeros(len(ix), len(info["words"]), device=GPU, dtype=torch.double).scatter_add_(
        1, ix, p
    )


def aggregate(p, info):
    a = rect(p, info)
    ix = tensor(info["word_community"], torch.long).expand(len(a), -1)
    return torch.zeros(len(a), len(a), device=GPU, dtype=torch.double).scatter_add_(1, ix, a)


def balanced_distance(g, r, arms, lag=8):
    a, b = arms
    return measures(
        g.get(a, r, lag),
        g.get(b, r, lag),
        g.get(a, r, lag, field="bins"),
        g.get(b, r, lag, field="bins"),
    )


def row_metrics(g, info, text):
    data = {}
    cues = CFG["core"]
    block = [balanced_distance(g, r, ("AB", "BA")) for r in (0, 1)]
    ctrl = [balanced_distance(g, r, ("within0", "within1")) for r in (0, 1)]
    for name, u in (("block", block), ("control", ctrl)):
        for k in u[0]:
            data[f"{name}_{k}"] = float(torch.stack([z[k] for z in u]).mean())
    diff = torch.stack([b["tv"] - c["tv"] for b, c in zip(block, ctrl)]).mean(0)
    data["excess"] = float(diff.mean())
    data["worst_case_excess"] = data["block_prefix_tv"] - data["control_upper"]
    sensitive = [cues.index(x) for x in info["sensitive_cues"]]
    data["sensitive_minus_other"] = float(
        diff[sensitive].mean() - diff[[j for j in range(len(cues)) if j not in sensitive]].mean()
    )
    y = [g.get(a, r) for r in (0, 1) for a in ("AB", "BA")]
    g0, g1 = y[0] - y[1], y[2] - y[3]
    data["signed_cosine"] = float(cosine(g0, g1))
    data["signed_correlation"] = float(corr(g0, g1))
    data["matching_margin"] = float(matching(*y, h2))
    data["correct"] = float((data["matching_margin"] > 0) + 0.5 * (data["matching_margin"] == 0))
    data["generic_margin"] = float(
        matching(*[g.get(a, r) for r in (0, 1) for a in ("within0", "within1")], h2)
    )
    data["community_margin"] = float(matching(*[aggregate(z, info) for z in y], h2))
    spec = [torch.linalg.svdvals(rect(z, info)) for z in y]
    euclid = lambda a, b: (a - b).square().mean()
    data["spectral_margin"] = float(matching(*spec, euclid))
    data["weighted_overlap"] = float(
        torch.stack(
            [
                (torch.minimum(a, b).sum(-1) / torch.maximum(a, b).sum(-1).clamp_min(1e-15)).mean()
                for a, b in ((y[0], y[1]), (y[2], y[3]))
            ]
        ).mean()
    )
    data["stable_top1"] = float(
        torch.stack(
            [(a.argmax(-1) == b.argmax(-1)).double().mean() for a, b in ((y[0], y[1]), (y[2], y[3]))]
        ).mean()
    )
    for k in (1, 3):
        cert = [topk(a, k) for a in y]
        for j, s in enumerate(("fixed", "open")):
            data[f"top{k}_{s}"] = float(torch.stack([z[j] for z in cert]).double().mean())
    for k in ("bag", "recent", "sem_mean", "lex_decay", "sem_decay", "full"):
        v = [text[g.f["id"], r, a][k] for r in (0, 1) for a in ("AB", "BA")]
        z = matching(*v, euclid)
        data[f"text_{k}_margin"] = float(z if z.abs() > 1e-14 else z * 0)
    edge = [g.get(a, r) for r in (0, 1) for a in PRIMARY]
    rdm = []
    for r in (0, 1):
        rdm.append(
            torch.stack(
                [h2(edge[4 * r + i], edge[4 * r + j]) for i, j in itertools.combinations(range(4), 2)]
            )
        )
    data["order_RDM_rewrite_corr"] = float(corr(*rdm))
    for field in ("probe", "answer"):
        local = [g.get(a, r, field=field).double() for r in (0, 1) for a in PRIMARY]
        for l in range(len(local[0])):
            d = torch.stack(
                [((local[r * 4][l] - local[r * 4 + 1][l]).square().mean()).sqrt() for r in (0, 1)]
            ).mean()
            data[f"{field}_layer{l + 1}_rms"] = float(d)
            within = []
            for r in (0, 1):
                hv = torch.stack(
                    [
                        (local[4 * r + i][l] - local[4 * r + j][l]).square().mean()
                        for i, j in itertools.combinations(range(4), 2)
                    ]
                )
                within.append(corr(hv, rdm[r]))
            data[f"{field}_layer{l + 1}_RSA"] = float(torch.stack(within).mean())
    for a, b in (
        ("pureAB", "pureBA"),
        ("aloneA", "sameA"),
        ("aloneA", "aloneB"),
        ("AB", "random"),
        ("AB", "neutral"),
    ):
        data[f"contrast_{a}_{b}"] = float(measures(g.get(a), g.get(b))["tv"].mean())
    for lab, ai, pr in (("alternate_anchor", 1 - g.ai, g.pr), ("alternate_probe", g.ai, 1 - g.pr)):
        if ("AB", 0, 8, ai, pr, "standard") in g.lookup:
            data[lab + "_tv"] = float(
                measures(g.get("AB", ai=ai, pr=pr), g.get("BA", ai=ai, pr=pr))["tv"].mean()
            )
            data[lab + "_cosine"] = float(
                cosine(g0, g.get("AB", ai=ai, pr=pr) - g.get("BA", ai=ai, pr=pr))
            )
    return data, diff


def time_readouts(g):
    if ("AB", 0, 64, g.ai, g.pr, "standard") not in g.lookup:
        return [], {}
    record = []
    for lag in LAGS:
        x = balanced_distance(g, 0, ("AB", "BA"), lag)
        row = g.meta["rows"][g.ix("AB", lag=lag)]
        record.append(
            dict(
                family=g.f["id"],
                model=g.model,
                lag=lag,
                neutral_tokens=row["neutral_tokens"],
                answer_offset=row["answer_offset"],
                exact=g.good(("AB", "BA"), 0, lag),
                **{n: float(v.mean()) for n, v in x.items()},
            )
        )
    data = {}
    for a, b in (("shortAB", "shortBA"), ("repeatAB", "repeatBA"), ("cycleAB", "cycleBA")):
        data[a] = float(measures(g.get(a), g.get(b))["tv"].mean())
    for suffix in ("long", "related"):
        if ("AB", 0, 8, g.ai, g.pr, suffix) in g.lookup:
            data[suffix] = float(
                measures(g.get("AB", suffix=suffix), g.get("BA", suffix=suffix))["tv"].mean()
            )
            data[suffix + "_tokens"] = g.meta["rows"][g.ix("AB", suffix=suffix)]["neutral_tokens"]
    c = balanced_distance(g, 0, ("within0", "within1"), 16)
    data["excess16"] = record[5]["tv"] - float(c["tv"].mean())
    data["control16"] = float(c["tv"].mean())
    data["natural16"] = g.good(PRIMARY, 0, 16)
    return record, data


def analysis(args, device):
    text = history_features()
    cal = read(OUT / "calibration.json")["models"]
    allrows = []
    bycue = []
    lagrows = []
    times = []
    outputs = {}
    all_preds = []
    forecast_rows = []
    raw_p = []
    hypkeys = []
    for m in MODELS:
        info = cal[m]
        eps = info["precision"]["allowance"]
        group = getgroup(m, "evaluation")
        rows = []
        for g in group:
            vals, cue = row_metrics(g, info, text)
            rid = g.f["id"]
            row = dict(model=m, family=rid, eligible=g.eligible(), **vals)
            rows.append(row)
            allrows.append(row)
            bycue.extend(
                dict(model=m, family=rid, eligible=g.eligible(), cue=c, excess=float(v))
                for c, v in zip(CFG["core"], cue)
            )
            l, t = time_readouts(g)
            lagrows.extend(l)
            if t:
                times.append(dict(model=m, family=rid, **t))
        natural = [r for r in rows if r["eligible"]]

        def S(k, which=natural, offset=0):
            return stat([v[k] - offset for v in which if k in v])

        summary = (
            {
                k: S(k)
                for k in sorted(
                    set().union(*(r.keys() for r in natural)) - {"model", "family", "eligible"}
                )
            }
            if natural
            else {}
        )
        h1 = S("excess", offset=eps + 0.002)
        h2s = S("matching_margin")
        t = [a for a in times if a["model"] == m and a["natural16"]]
        persistent = stat([a["excess16"] - eps for a in t])
        data = time_data(group, text)
        report_forecast = {}
        components = []
        if data is not None:
            ownfits = load_arrays(OUT / "fits" / (m + ".npz"))
            for source in (m, ("phi" if m == "qwen" else "qwen")):
                fits = ownfits if source == m else load_arrays(OUT / "fits" / (source + ".npz"))
                selected = cal[source]["forecast"]["selected"]
                a, b = forecasts.loss_table(data, fits)
                losses = {
                    **{"schedule_" + k: v for k, v in a.items()},
                    **{"checkpoint_" + k: v for k, v in b.items()},
                }
                incumbent = a[selected["schedule"]]
                check = b[selected["checkpoint"]]
                pers = b["persistence"]
                report_forecast[source] = dict(
                    selected=selected,
                    schedule_gain=stat(incumbent - check),
                    persistence_gain=stat(pers - check),
                    losses={k: stat(v) for k, v in losses.items()},
                )
                for i, fid in enumerate(data["ids"]):
                    forecast_rows.append(
                        dict(
                            model=m,
                            fit_source=source,
                            family=fid,
                            **{k: float(v[i]) for k, v in losses.items()},
                        )
                    )
                if m == source:
                    components = [stat(pers - check), stat(incumbent - check)]
                    pred0, pred1 = forecasts.predict(data, fits)
                    for j, fid in enumerate(data["ids"]):
                        for it, lag in enumerate(LAGS[1:]):
                            for k in range(2):
                                vec = fits["V2"][k]
                                all_preds.append(
                                    dict(
                                        model=m,
                                        family=fid,
                                        lag=lag,
                                        component=k + 1,
                                        observed=float(data["y"][j, it + 1] @ vec),
                                        schedule=float(pred0[selected["schedule"]][j, it] @ vec),
                                        checkpoint=float(pred1[selected["checkpoint"]][j, it] @ vec),
                                        persistence=float(data["y"][j, it] @ vec),
                                    )
                                )
        h3s = [persistent, *components]
        P = [
            h1["sign_p"] if len(natural) >= 24 else 1.0,
            h2s["sign_p"] if len(natural) >= 24 and h2s["positive"] >= 0.60 else 1.0,
            max(z["sign_p"] for z in h3s) if len(h3s) == 3 and min(v["n"] for v in h3s) >= 12 else 1.0,
        ]
        if m != "nemo":
            raw_p.extend(P)
            hypkeys.extend([(m, f"H{i + 1}") for i in range(3)])
        gate = (
            len(natural) > 0
            and summary["block_tv"]["lo"] > eps
            and sum(r["block_tv"] > eps for r in natural) / len(natural) >= 0.75
        )
        outputs[m] = dict(
            model=m,
            primary=m != "nemo",
            families=len(rows),
            eligible=len(natural),
            excluded=[r["family"] for r in rows if not r["eligible"]],
            exact_cells=sum(z["factual"]["exact"] for g in group for z in g.meta["rows"]),
            total_cells=sum(len(g.meta["rows"]) for g in group),
            allowance=eps,
            metrics=summary,
            supplied=dict(excess=S("excess", rows), matching_margin=S("matching_margin", rows)),
            sensitive_cues=info["sensitive_cues"],
            H1_centered=h1,
            H2_matching=h2s,
            H3_components=h3s,
            raw_p=P,
            mechanism_gate=gate,
            forecasts=report_forecast,
            lag={
                str(l): stat(
                    [r["tv"] for r in lagrows if r["model"] == m and r["lag"] == l and r["exact"]]
                )
                for l in LAGS
            },
        )
    for (m, h), v in zip(hypkeys, holm(raw_p)):
        outputs[m].setdefault("decisions", {})[h] = dict(holm_p=v, qualified=v <= 0.05)
    put(OUT / "findings.json", outputs)
    write_rows(OUT / "family_estimates.csv", allrows)
    write_rows(OUT / "cue_estimates.csv", bycue)
    write_rows(OUT / "temporal_estimates.csv", lagrows)
    write_rows(OUT / "exposure_controls.csv", times)
    dump_gz(OUT / "forecast_errors.csv.gz", forecast_rows)
    dump_gz(OUT / "forecast_coordinates.csv.gz", all_preds)
    print(
        {
            m: (
                v["eligible"],
                v["metrics"].get("excess", {}).get("mean"),
                v.get("decisions"),
                v["mechanism_gate"],
            )
            for m, v in outputs.items()
        }
    )
