"""Preregistered primary observer; labels are revealed only after the anonymous score."""

from persona_associations.io import write_rows
from .graph import *
from .statistics import estimate, sign_tail, holm


def evaluate(model, fs, laws, only=None):
    ref = load_arrays(OUT / "calibration" / (model + ".npz"))
    fit = read(OUT / "calibration" / (model + ".json"))
    parts = ref["parts"]
    source, target, _ = boundary(laws, parts)
    # A blinded target sign shared by the repeated views of one family. No IDs enter the predictor.
    gen = generator(2029 if model == "qwen" else 2030)
    all_signs = 2 * torch.randint(2, (192,), device=GPU, generator=gen) - 1
    hidden = all_signs[[f["index"] for f in fs]]
    observed = target * hidden[:, None, None, None, None]
    results = {}
    for name in only or fit["scales"]:
        method, mode = name.split(".")
        sg, tg = gains(ref["a"], parts, mode)
        pred = (
            source_prediction(source, ref["W_" + method], sg, tg, method == "marginal")
            * fit["scales"][name]
        )
        blind = measurements(pred, observed)["margin"]
        m = measurements(pred, target)
        assert torch.allclose(blind * hidden, m["margin"], rtol=0, atol=1e-18)
        m["accuracy"] = accuracy(blind, fit["floors"][name]) * hidden + (1 - hidden) / 2
        assert torch.equal(m["accuracy"], accuracy(m["margin"], fit["floors"][name]))
        results[name] = m
    return results, fit


def one_model(model):
    fs, laws, eligible = load_cohort(model, "evaluation")
    res, fit = evaluate(model, fs, laws)
    choice = fit["choices"]
    summaries = {}
    tables = []
    for i, (key, values) in enumerate(res.items()):
        summaries[key] = {
            v: estimate(x[eligible], i * 9 + j) for j, (v, x) in enumerate(values.items())
        }
        for j, f in enumerate(fs):
            tables.append(
                dict(
                    family=f["id"],
                    method=key,
                    natural=bool(eligible[j]),
                    **{k: float(x[j]) for k, x in values.items()},
                )
            )
    matched_graphs = {}
    for index, method in enumerate(GRAPH):
        candidates = [r for r in fit["rows"] if r["key"].split(".")[0] == method]
        selected = min(
            candidates, key=lambda r: (-r["validation_accuracy"], r["validation_mse"], r["key"])
        )["key"]
        genuine = res[selected]["accuracy"][eligible]
        matched_graphs[selected] = {
            control: estimate(genuine - res[prefix + selected]["accuracy"][eligible], 930 + index)
            for control, prefix in (
                ("strength_null_gain", "null_"),
                ("label_shuffle_gain", "label_"),
            )
        }
    out = {}
    for ending, mask in (("natural", eligible), ("supplied", torch.ones_like(eligible))):
        a, b, c = [res[choice[k]]["accuracy"][mask] for k in ("graph", "baseline", "null")]
        h1 = sign_tail(a - 0.5)
        against_base = sign_tail(a - b)
        against_null = sign_tail(a - c)
        out[ending] = dict(
            n=len(a),
            h1=h1,
            h2=dict(
                p=max(against_base["p"], against_null["p"]),
                baseline=against_base,
                null=against_null,
            ),
            graph=estimate(a, 100),
            baseline=estimate(b, 101),
            null=estimate(c, 102),
            baseline_gain=estimate(a - b, 103),
            null_gain=estimate(a - c, 104),
            paired_other_metrics={
                group: {
                    metric: estimate(
                        (res[choice["graph"]][metric][mask] - res[choice[group]][metric][mask])
                        * (-1 if metric == "mse" else 1),
                        850 + j,
                    )
                    for j, metric in enumerate(("mse", "cosine", "margin", "direction"))
                }
                for group in ("baseline", "null")
            },
            accuracy_counts={
                k: int((a == v).sum()) for k, v in (("correct", 1), ("tie", 0.5), ("reversed", 0))
            },
        )
    write_rows(OUT / "tables" / (model + "_primary.csv"), tables)
    return dict(choices=choice, populations=out, methods=summaries, matched_graphs=matched_graphs)


def run(args, device):
    result = {m: one_model(m) for m in CFG["models"]}
    p = [result[m]["populations"]["natural"][h]["p"] for m in CFG["models"] for h in ("h1", "h2")]
    adj = iter(holm(p))
    for m in CFG["models"]:
        x = result[m]["populations"]["natural"]
        for h in ("h1", "h2"):
            val = next(adj)
            practical = (
                x["graph"]["mean"] >= CFG["practical_h1"]
                if h == "h1"
                else min(x["baseline_gain"]["mean"], x["null_gain"]["mean"]) >= CFG["practical_h2"]
            )
            x[h].update(
                adjusted_p=val,
                practical=practical,
                minimum_n=x["n"] >= CFG["minimum_eligible"],
                supported=(val <= 0.05 and practical and x["n"] >= CFG["minimum_eligible"]),
            )
    put(OUT / "primary.json", result)
