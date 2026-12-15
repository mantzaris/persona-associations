"""Separate randomized realizations, balanced ensembles, masked residuals and matched controls."""

from .common import *
from .inference import cohort
from .observer import (
    split_views,
    forecast,
    measures,
    preprocess,
    diagnostics,
    calibrate,
    direction,
    learned_transport,
    stratified,
)
from .populations import hard, canonical, hierarchy


def ensemble_inputs(m, ref, book, spec, d, train):
    chosen = spec["choices"]["population"]
    name, mode = chosen.split(".")
    target = spec["methods"][name]
    k = target["k"]
    rank = target["rank"]
    p = book["parts"]
    x, y = split_views(d[train], p)
    true = []
    shuffled = []
    a = ref["a"]
    q, ix, undo = canonical(prob(ref["neutrals"][:3].mean(0)), WORDS)
    gen = rng(452)
    for j in range(24):
        typ = target["basis_key"].rsplit("_", 1)[0]
        tu, tv, *_ = hard(q, k, 2071 + j * 17, tied=typ == "tied_dc")
        if typ == "nested" and k != 16:
            raise ValueError("A finer starting hierarchy is required")
        u, v = tu[undo], tv[undo]
        l, r = learned_transport(
            u,
            v,
            p,
            x,
            y,
            book["source_gain_" + mode],
            book["target_gain_" + mode],
            rank,
        )
        true.append((l, r))
        # Preserve the correspondence of source/destination labels at each word. Joint degree
        # strata control both strength ranks, allowing a tied genuine partition to remain tied.
        o = a.sum(1).argsort().argsort() // 16
        i = a.sum(0).argsort().argsort() // 16
        joint = 4 * o + i
        perm = torch.arange(64, device=GPU)
        for g in joint.unique():
            ids = torch.where(joint == g)[0]
            perm[ids] = ids[torch.randperm(len(ids), device=GPU, generator=gen)]
        l, r = learned_transport(
            u[perm],
            v[perm],
            p,
            x,
            y,
            book["source_gain_" + mode],
            book["target_gain_" + mode],
            rank,
        )
        shuffled.append((l, r))
    for key, ops in (("genuine24", true), ("joint_strength24", shuffled)):
        book[key + "_l"], book[key + "_r"] = [torch.stack(a) for a in zip(*ops)]
        spec["methods"][key] = dict(kind="ensemble_ridge", k=k, modes=[mode], group=key)
    return mode


def score_model(m, stage):
    ids, p, ok, sp = old(m)
    da = contrast(p)
    train = sp["train"] & ok
    design = read(OUT / "design.json")
    spec = read(OUT / "observers.json")["models"][m]
    book = load_arrays(OUT / "observers" / (m + ".npz"))
    ref = load_arrays(V6 / "calibration" / (m + ".npz"))
    mode = ensemble_inputs(m, ref, book, spec, da, train)
    xa, ya = split_views(da, book["parts"])
    if stage == "fresh":
        ids = design["assigned"]
        a, mask = cohort(m, "core", ids)
        d = contrast(a)
    else:
        mask = sp["test"] & ok
        d = da
        ids = [f["id"] for f in ids]
    x, y = split_views(d, book["parts"])
    rows = []
    detailed = []
    eps = read(OUT / "pilot_checks.json")["models"][m]["scores"]

    def action(key, variant, axis, part, mask, draw=None, custom=None):
        met = spec["methods"]
        name, scaling = key.split(".")

        def make(z):
            out = forecast(z, book, met, key, variant, draw)
            if variant == "neutral_relative":
                out = out / book["target_gain_scaled"]
            return out

        def target(yy):
            return (
                yy / book["target_gain_scaled"]
                if variant == "neutral_relative"
                else preprocess(yy, variant)
            )

        pred = make(x)
        tar = target(y)
        r = measures(pred, tar, part)
        fit = spec["fits"].get(key) if draw is None and variant == "all" else None
        if fit is None:
            zz = measures(make(xa[train]), target(ya[train]), part)
            en = zz["energy"].mean()
            scale = (
                float(
                    (zz["dot"].mean() / en.clamp_min(1e-100)).clamp(
                        0.01 * (zz["target"].mean() / en.clamp_min(1e-100)).sqrt(),
                        10 * (zz["target"].mean() / en.clamp_min(1e-100)).sqrt(),
                    )
                )
                if en > 1e-30
                else 0.0
            )
            tol = 1e-6
        else:
            scale = fit["scale"]
            tol = next(
                (ep["tolerance"] for ep in eps.values() if ep["method"] == key),
                fit["tolerance"],
            )
        z = {k: v[mask] for k, v in r.items()}
        c = z["cos"] if scale > 0 else torch.zeros_like(z["cos"])
        ac = direction(c, tol)
        active = ac != 0.5
        diag = dict(
            n=len(ac),
            scale=scale,
            tolerance=tol,
            energy=float(z["energy"].mean() * scale**2),
            mse=float(
                (z["target"] + scale**2 * z["energy"] - 2 * scale * z["dot"]).mean()
            ),
            edge_sign=float(z["edge_sign"].mean()) if scale > 0 else None,
            ties=int((~active).sum()),
            conditional=float(ac[active].mean()) if active.any() else None,
            accuracy=summary(ac, 537),
            cosine=summary(c, 538),
        )
        rows.append(
            dict(
                model=m,
                cohort=stage,
                scope=axis,
                representation=variant,
                key=key,
                draw=draw,
                **diag,
            )
        )
        return c, ac

    primary = slice(0, 8)
    for key in spec["choices"].values():
        for name, sl in (
            ("all", primary),
            ("balanced", slice(0, 4)),
            ("unrestricted", slice(4, 8)),
            ("semantic_distance", slice(8, 10)),
        ):
            for variable in ("all", "demean", "nonself", "neutral_relative"):
                action(key, variable, name, sl, mask)
    keys = [
        "random." + mode,
        "raked." + mode,
        "uniform.raw",
        "embedding_neighbors.raw",
        "neutral_profiles.raw",
        "strength_8.raw",
        "embedding_8.raw",
        "co_dc_8.raw",
        "zero.raw",
    ]
    for key in keys:
        action(key, "all", "all", primary, mask)
    for key in ("matched." + mode, "genuine24." + mode, "joint_strength24." + mode):
        aggregate = action(key, "all", "ensemble", primary, mask)
        draws = [action(key, "all", "realization", primary, mask, j) for j in range(24)]
        acc = torch.stack([x[1] for x in draws])
        angles = torch.stack([x[0] for x in draws])
        detailed.append(
            dict(
                key=key,
                individual_mean_accuracy=summary(acc.mean(0), 115),
                ensemble_minus_individual_accuracy=summary(
                    aggregate[1] - acc.mean(0), 116
                ),
                ensemble_minus_individual_angle=summary(
                    aggregate[0] - angles.mean(0), 117
                ),
                range_of_individual_accuracies=acc.mean(1)
                .quantile(tensor([0.0, 1.0]))
                .tolist(),
            )
        )
    if stage == "fresh":
        fam = {a["id"]: a for a in read(DATA / "families.json")}
        votes = {f["family"]: f for f in read(OUT / "provenance.json")["nearest_prior"]}
        derivative = tensor([max(votes[q]["cosines"]) for q in ids])
        median = derivative.median()
        for label, sub in (
            (
                "source_nemo",
                tensor([fam[q]["source"] == "nemo" for q in ids], torch.bool),
            ),
            (
                "source_small",
                tensor([fam[q]["source"] == "small" for q in ids], torch.bool),
            ),
            ("prior_topic_similarity_upper", derivative >= median),
            ("prior_topic_similarity_lower", derivative < median),
        ):
            for key in spec["choices"].values():
                action(key, "all", label, primary, mask & sub)
        within, other = cohort(m, "within", design["within"])
        wx, wy = split_views(contrast(within), book["parts"])
        common = mask[: len(other)] & other
        for label, key in spec["choices"].items():
            sc = spec["fits"][key]["scale"]
            t = eps[label]["tolerance"]
            vectors = []
            for xx, yy in ((x[: len(other)], y[: len(other)]), (wx, wy)):
                z = measures(forecast(xx, book, spec["methods"], key) * sc, yy)
                vectors.append(z)
            core, control = vectors
            detailed.append(
                dict(
                    key=key,
                    matched_control_n=int(common.sum()),
                    block_angle=summary(core["cos"][common], 122),
                    within_angle=summary(control["cos"][common], 122),
                    block_minus_within=summary(
                        (core["cos"] - control["cos"])[common], 123
                    ),
                    core_accuracy=summary(direction(core["cos"], t)[common], 124),
                    within_accuracy=summary(direction(control["cos"], t)[common], 124),
                )
            )
    return rows, detailed


def run(args, device):
    stage = args[0] if args else "archive"
    rows = []
    extra = {}
    for m in MODELS:
        r, extra[m] = score_model(m, stage)
        rows += r
    rows_csv("observer_sensitivities_" + stage + ".csv", rows)
    put(
        OUT / ("observer_sensitivities_" + stage + ".json"),
        dict(device=device, rows=rows, ensembles_and_controls=extra),
    )
