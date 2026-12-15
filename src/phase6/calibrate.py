"""Fit on development, compare candidates on validation, then seal each independent observer."""

from .graph import *
from .statistics import power


def build(model):
    menu = read(OUT / "instrument.json")
    n = menu["size"]
    neutral = torch.stack(
        [load_arrays(OUT / "reference" / model / f"neutral_{i}.npz")["p"][:, :n] for i in range(4)]
    )
    a = neutral.mean(0)
    emb = load_arrays(OUT / "features/text.npz")["emb"]
    parts = partitions(n)
    fd, ld, ed = load_cohort(model, "development")
    fv, lv, ev = load_cohort(model, "validation")
    sx, ty, d = boundary(ld, parts)
    vx, vy, _ = boundary(lv, parts)
    cov = torch.einsum("frik,frjk->ij", d[ed], d[ed]) / (max(int(ed.sum()), 1) * 2 * n)
    assert ed.any() and ev.any()
    comm = communities(a, 8, "directed", 315)
    cross_cov = torch.einsum("frik,frjk->ij", d[ed].flip(1), d[ed]) / (int(ed.sum()) * 2 * n)
    ref = dict(
        a=a,
        emb=emb,
        freq=tensor(read(OUT / "features/lexical.json")["per_million"]),
        cov=cov,
        cross_cov=cross_cov,
        comm=comm,
    )
    nulls, report = balanced_nulls(a)
    rank = torch.randperm(n, generator=generator(473), device=GPU)
    perm = a[rank][:, rank]
    ops = make_operators(ref, parts, nulls, perm)
    # A development-only second acquisition at different packing provides the orientation tolerance.
    _, alt, _ = boundary(
        load_arrays(OUT / "precision" / model / "N000.npz")["alternate"].unsqueeze(0), parts
    )
    ax, _, _ = boundary(
        load_arrays(OUT / "precision" / model / "N000.npz")["alternate"].unsqueeze(0), parts
    )
    rows = []
    scales = {}
    floors = {}
    validation = {}
    for k, op in ops.items():
        for mode in ("raw", "neutral_gain"):
            name = k + "." + mode
            sg, tg = gains(a, parts, mode)
            x = source_prediction(sx, op, sg, tg, k == "marginal")
            met = measurements(x, ty)
            scale = float(
                (met["margin"][ed].sum() / met["energy"][ed].sum().clamp_min(1e-30)).clamp(0, 10)
            )
            scales[name] = scale
            sensitivity = measurements(
                source_prediction(ax, op, sg, tg, k == "marginal") * scale, alt
            )["margin"]
            tol = max(1e-12, 4 * float((met["margin"][:1] * scale - sensitivity).abs().max()))
            floors[name] = tol
            valid = measurements(source_prediction(vx, op, sg, tg, k == "marginal") * scale, vy)
            va = accuracy(valid["margin"][ev], tol)
            validation[name] = va
            rows.append(
                dict(
                    key=name,
                    train_scale=scale,
                    tie_limit=tol,
                    development_accuracy=float(accuracy(met["margin"][ed] * scale, tol).mean()),
                    validation_accuracy=float(va.mean()),
                    validation_mse=float(valid["mse"][ev].mean()),
                    validation_cosine=float(valid["cosine"][ev].mean()),
                )
            )

    def choose(keys):
        choices = [x for x in rows if x["key"].split(".")[0] in keys]
        return sorted(
            choices, key=lambda x: (-x["validation_accuracy"], x["validation_mse"], x["key"])
        )[0]["key"]

    choices = dict(
        graph=choose(GRAPH), baseline=choose(OTHER), null=choose(["null_" + t for t in GRAPH])
    )
    from .statistics import validation_power

    expectation = validation_power(*(validation[choices[k]] for k in ("graph", "baseline", "null")))
    arrays = {
        **ref,
        "parts": parts,
        "nulls": nulls,
        "permuted": perm,
        "neutrals": neutral,
        **{"W_" + k: v for k, v in ops.items()},
    }
    checkpoint(OUT / "calibration" / (model + ".npz"), **arrays)
    put(
        OUT / "calibration" / (model + ".json"),
        dict(
            choices=choices,
            scales=scales,
            floors=floors,
            rows=rows,
            validation_power=expectation,
            null_audit=report,
            development_n=int(ed.sum()),
            validation_n=int(ev.sum()),
            word_count=n,
            label_permutation=rank.tolist(),
        ),
    )


def run(args, device):
    models = args or CFG["models"]
    assert all(m in CFG["models"] for m in models)
    for m in models:
        build(m)
    if not args:
        put(OUT / "calibration" / "power.json", power())
