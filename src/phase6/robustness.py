"""Prospective node removal, edge removal and measurement-budget curves on the named square."""

from .graph import *
from .network_stats import roles
from .statistics import estimate
from persona_associations.io import write_rows


def reduced(d, ref, parts, key, scale, keep, edge=None, observed=None):
    method, mode = key.split(".")
    a = ref["a"]
    n = len(a)
    # Induce the graph on surviving nodes so a normalized empty row cannot reintroduce a deleted vertex.
    take = torch.where(keep)[0]
    index = torch.full((n,), -1, device=GPU, dtype=torch.long)
    index[take] = torch.arange(len(take), device=GPU)
    topology = a if edge is None else a * edge
    subref = {
        **ref,
        "a": topology[take][:, take],
        "comm": ref["comm"][take],
        "emb": ref["emb"][take],
    }
    for field in ("cov", "cross_cov"):
        if field in ref:
            subref[field] = ref[field][take][:, take]
    amp = (a + 1e-4).pow(0.25) if mode == "neutral_gain" else torch.ones_like(a)
    margins = []
    loss = []
    for fixed in parts:
        s0, t0 = fixed
        s = s0[keep[s0]]
        t = t0[keep[t0]]
        if observed is not None:
            s = s[observed[s]]
        if not len(s) or not len(t):
            continue
        w = weights(method, subref, (index[s], index[t]))
        x = d[:, :, s][:, :, :, take]
        y = d.flip(1)[:, :, t][:, :, :, take]
        pred = scale * amp[t][:, take] * (w @ (x / amp[s][:, take]))
        margins.append((pred * y).mean((1, 2, 3)))
        loss.append((pred - y).square().mean((1, 2, 3)))
    if not margins:
        return d.new_zeros(len(d)), d.new_zeros(len(d))
    return torch.stack(margins).mean(0), torch.stack(loss).mean(0)


def run_model(m):
    fs, p, ok = load_cohort(m, "evaluation")
    ref = load_arrays(OUT / "calibration" / (m + ".npz"))
    fit = read(OUT / "calibration" / (m + ".json"))
    _, _, d = boundary(p[ok], ref["parts"])
    n = len(ref["a"])
    role = roles(ref["a"], ref["comm"])
    g = generator(784)
    _, train, _ = load_cohort(m, "development")
    _, _, td = boundary(train, ref["parts"])
    importance = (td[:, 0] * td[:, 1]).sum(-1).abs().mean(0)
    key = fit["choices"]["graph"]
    scale = fit["scales"][key]
    eps = fit["floors"][key]
    keep_all = torch.ones(n, dtype=torch.bool, device=GPU)
    strengths = role["in_strength"] + role["out_strength"]
    orderings = {
        "strength": strengths.argsort(descending=True),
        "bridges": role["participation"].argsort(descending=True),
        "peripheral": strengths.argsort(),
        "development_contribution": importance.argsort(descending=True),
    }
    rows = []
    family_accuracies = {}
    full, _ = reduced(d, ref, ref["parts"], key, scale, keep_all)

    def record(name, fraction, ms, es, **extra):
        vals = torch.stack([accuracy(x, eps) for x in ms]).mean(0)
        family_accuracies[name, fraction] = vals
        errors = torch.stack(es).mean(0)
        rec = dict(
            policy=name,
            fraction=fraction,
            accuracy=estimate(vals),
            paired_change=estimate(vals - accuracy(full, eps)),
            mse=estimate(errors),
        )
        rec.update(extra)
        rows.append(rec)

    random_orders = [torch.randperm(n, device=GPU, generator=g) for _ in range(12)]
    for fraction in (0, 0.125, 0.25, 0.5, 0.75):
        k = round(n * fraction)
        for name, orders in {
            **{a: [v] for a, v in orderings.items()},
            "random_nodes": random_orders,
        }.items():
            ms = []
            es = []
            for order in orders:
                keep = keep_all.clone()
                keep[order[:k]] = False
                a, b = reduced(d, ref, ref["parts"], key, scale, keep)
                ms.append(a)
                es.append(b)
            record(name, fraction, ms, es)
        idx = torch.where(~torch.eye(n, device=GPU, dtype=torch.bool).flatten())[0]
        asort = idx[ref["a"].flatten()[idx].argsort(descending=True)]
        for name, orders in (
            ("strong_edges", [asort]),
            (
                "random_edges",
                [idx[torch.randperm(len(idx), device=GPU, generator=g)] for _ in range(8)],
            ),
        ):
            ms = []
            es = []
            for order in orders:
                mask = torch.ones(n * n, device=GPU, dtype=torch.bool)
                mask[order[: round(len(idx) * fraction)]] = False
                a, b = reduced(d, ref, ref["parts"], key, scale, keep_all, edge=mask.reshape(n, n))
                ms.append(a)
                es.append(b)
            record(name, fraction, ms, es)
    for c in ref["comm"].unique().tolist():
        keep = ref["comm"] != c
        a, b = reduced(d, ref, ref["parts"], key, scale, keep)
        record("remove_community", float((~keep).double().mean()), [a], [b], community=c)
    # Retain every target and response; only the independent source measurement budget changes.
    for budget in (4, 8, 16, 32, 48, 64):
        if budget > n:
            continue
        for name, orders in (
            ("random_probes", random_orders),
            ("development_probes", [orderings["development_contribution"]]),
            ("bridge_probes", [orderings["bridges"]]),
        ):
            ms = []
            es = []
            for order in orders:
                obs = ~keep_all
                obs[order[:budget]] = True
                a, b = reduced(d, ref, ref["parts"], key, scale, keep_all, observed=obs)
                ms.append(a)
                es.append(b)
            record(name, budget / n, ms, es, budget=budget)
    for record in rows:
        name, fraction = record["policy"], record["fraction"]
        control = (
            "random_nodes"
            if name in orderings
            else "random_probes"
            if name in ("bridge_probes", "development_probes")
            else "random_edges"
            if name == "strong_edges"
            else None
        )
        if control is not None:
            record["paired_vs_random"] = estimate(
                family_accuracies[name, fraction] - family_accuracies[control, fraction]
            )
    return rows


def run(args, device):
    put(OUT / "robustness.json", {m: run_model(m) for m in CFG["models"]})
