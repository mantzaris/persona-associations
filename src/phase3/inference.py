"""Family-indexed tensors and frozen, grouped development estimators."""

from .common import *
from .design import TOPICS, topic_id, split, DIMS


def block(model, ids, ai=0, kind="ordinary"):
    vocab = read(OUT / "vocabulary.json")
    cues = vocab["core"]
    targets = vocab["targets"]
    external = load_arrays(OUT / "history_only.npz")
    order = read(OUT / "history_only.json")["ids"]
    mapping = {s: i for i, s in enumerate(order)}
    storage = {}
    eligible = []
    metarows = []

    def add(k, val):
        storage.setdefault(k, []).append(val)

    for i in ids:
        for d in range(3):
            good = True
            for r in range(2):
                offsets = []
                for s in (-1, 1):
                    tag = f"{topic_id(i)}_{d}_{s}_{r}"
                    p = OUT / "assay" / model / f"{tag}_{ai}_{kind}"
                    meta = read(p.with_suffix(".json"))
                    x = load_arrays(p.with_suffix(".npz"))
                    anc = meta["anchor"]
                    offsets.append((anc["answer_offset"], anc["question_offset"]))
                    good &= bool(anc["matched"] and anc["terminated"])
                    l = x["logp"].double()
                    probs = l.exp()
                    mass = probs.sum(1)
                    pstar = torch.cat((probs, (1 - mass).clamp_min(0)[:, None]), 1)
                    add("logp", l)
                    add("net", pstar.sqrt().flatten())
                    add("clr", (l - l.mean(1, keepdim=True)).flatten())
                    beh = x["choice_logp"].double().softmax(1).reshape(3, 2, 2)
                    orient = torch.stack((beh[:, 0, 0], beh[:, 1, 1]), 1)
                    add("choice", orient)
                    add("beh", orient[1:].mean())
                    add("check", orient[0].mean())
                    choices = [
                        a["text"].strip().strip(".!").upper() if a["stop"] else "?"
                        for a in meta["choice_free"]
                    ]
                    flip = []
                    valid = []
                    for j in range(3):
                        f, g = choices[2 * j : 2 * j + 2]
                        ok = f in ("A", "B") and g in ("A", "B")
                        valid.append(ok)
                        flip.append(int(f == g) if ok else float("nan"))
                    add("flip", tensor(flip))
                    add("valid", tensor(valid))
                    idx = mapping[tag + "_shuffle" if kind == "shuffle" else tag]
                    add("semantic", external["semantic"][idx].double())
                    lex = external["lexical"][idx]
                    add("bag", lex[:128])
                    add("recency", lex[128:256])
                    add("length_sentiment", lex[256:])
                    add("answer", tensor([anc["p_first"], anc["answer_offset"], anc["question_offset"]]))
                    add("hidden", x["anchor_states"][2, 2].double())
                    add("positions", x["anchor_states"].double())
                    add("cues", x["cue_states"].double())
                    add("cosine", x["cosine"].double())
                    metarows.append(meta)
                good &= len(set(offsets)) == 1
            eligible.append(good)
    shape = (len(ids), 3, 2, 2)
    out = {k: torch.stack(v).reshape(*shape, *v[0].shape) for k, v in storage.items()}
    out["eligible"] = tensor(eligible, torch.bool).reshape(len(ids), 3)
    out["meta"] = metarows
    out["ids"] = list(ids)
    return out


BASES = ("bag", "recency", "length_sentiment", "semantic", "answer", "hidden")


def delta(x):
    return x[:, :, :, 1] - x[:, :, :, 0]


def finite_mean(x):
    keep = x.isfinite()
    return float(x[keep].mean()) if keep.any() else None


def safe_corr(x, y):
    a = x.flatten() - x.mean()
    b = y.flatten() - y.mean()
    return (a @ b) / (a.norm() * b.norm()).clamp_min(1e-15)


def pair_acc(x):
    return x.gt(0).double() + 0.5 * x.eq(0)


def center_direction(x):
    v = x.mean((0, 1))
    return v / v.norm().clamp_min(1e-14)


def fit_linear(x, y, reg):
    x = x.flatten(0, 1)
    y = y.flatten()
    scale = x.square().sum(1).mean().sqrt().clamp_min(1e-12)
    z = x / scale
    beta = z.T @ torch.linalg.solve(z @ z.T + reg * torch.eye(len(z), device=GPU, dtype=z.dtype), y)
    return beta / scale


def cv(x, y):
    n = x.shape[0]
    ix = torch.arange(n, device=GPU)
    regs = (0.1, 1.0, 10.0)
    scores = []
    for reg in regs:
        pred = torch.stack([x[i] @ fit_linear(x[ix != i], y[ix != i], reg) for i in range(n)])
        scores.append((pred - y).square().mean())
    j = int(torch.stack(scores).argmin())
    return regs[j], float(scores[j])


def input_spec(x, keys):
    scales = [x[k].square().sum(-1).mean().sqrt().clamp_min(1e-12) for k in keys]
    return torch.cat([x[k] / s for k, s in zip(keys, scales)], -1), torch.stack(scales)


def apply_spec(x, keys, scales):
    return torch.cat([x[k] / s for k, s in zip(keys, scales)], -1)


def model_fits(dev, validation, model):
    w = {}
    info = {}
    fkeys = ("net", "clr", *BASES)
    for d, dim in enumerate(DIMS):
        group = dev["eligible"][:, d]
        # If natural development coverage is inadequate, use the supplied cohort and disclose it.
        natural = int(group.sum()) >= 4
        if not natural:
            group = torch.ones_like(group)
        xx = {
            k: delta(dev[k])[group, d].flip([1]) for k in fkeys
        }  # opposite wording predicts the target
        y = delta(dev["beh"])[group, d]
        info[dim] = dict(development_families=int(group.sum()), trained_on_natural=natural, targets={})
        w[f"{d}_direction"] = center_direction(xx["net"])
        w[f"{d}_clrdir"] = center_direction(xx["clr"])
        for r in range(2):
            w[f"{d}_template{r}"] = center_direction(delta(dev["net"])[group, d, r : r + 1])
        for target_label, y0 in (("behavior", y), ("label", torch.ones_like(y))):
            specs = {k: [k] for k in fkeys}
            scores = {}
            for k, keys in specs.items():
                feat, scales = input_spec(xx, keys)
                reg, err = cv(feat, y0)
                scores[k] = err
                w[f"{d}_{target_label}_{k}_w"] = fit_linear(feat, y0, reg)
                w[f"{d}_{target_label}_{k}_s"] = scales
            best = min(BASES, key=scores.get)
            if target_label == "behavior" and float(y0.square().mean()) <= scores[best]:
                best = "zero"
            keys = ["net"] + ([] if best == "zero" else [best])
            feat, scales = input_spec(xx, keys)
            reg, err = cv(feat, y0)
            w[f"{d}_{target_label}_combined_w"] = fit_linear(feat, y0, reg)
            w[f"{d}_{target_label}_combined_s"] = scales
            info[dim]["targets"][target_label] = dict(
                best=best, combined_keys=keys, cv_mse=scores, combined_cv=err, combined_reg=reg
            )
        # Vocabulary/independent-probe halves each have their own development-only direction.
        m = len(read(OUT / "vocabulary.json")["targets"]) + 1
        for half in (0, 1):
            w[f"{d}_dirhalf{half}"] = center_direction(
                xx["net"].reshape(*xx["net"].shape[:2], -1, m)[:, :, half::2].flatten(2)
            )
        for tag, data in (("development", dev), ("validation", validation)):
            b = delta(data["beh"])[:, d]
            c = data["check"][:, d]
            recognition = float(
                ((c[:, :, 1] > 0.5).double().mean() + (c[:, :, 0] < 0.5).double().mean()) / 2
            )
            check_delta = float((c[:, :, 1] - c[:, :, 0]).mean())
            flip = finite_mean(data["flip"][:, d, :, :, 1:])
            valid = float(data["valid"][:, d, :, :, 1:].mean())
            corr = float(safe_corr(b[:, 0], b[:, 1]))
            info[dim][tag] = dict(
                r=corr,
                valid=valid,
                flips=flip,
                recognition=recognition,
                recognition_delta=check_delta,
                behavioral_mean=float(b.mean()),
                eligible=int(data["eligible"][:, d].sum()),
                check_pass=recognition >= 0.70 and check_delta >= 0.10,
                behavior_pass=valid >= 0.90 and flip is not None and flip <= 0.15 and corr >= 0.35,
            )
    # Centered variation is fit on all development settings. Test the held-out opposite rewrite.
    z = delta(dev["net"])
    zt = z.flatten(0, 2)
    _, sing, vh = torch.linalg.svd(zt, full_matrices=False)
    rank = min(4, len(sing))
    w["svd"] = vh[:rank]
    w["sing"] = sing
    gen = torch.Generator(device=GPU).manual_seed(SEED)
    random = torch.randn(zt.shape[-1], rank, generator=gen, device=GPU, dtype=zt.dtype)
    w["random"] = torch.linalg.qr(random, mode="reduced").Q.T
    neutral = torch.stack(
        [
            load_arrays(OUT / "assay" / model / f"{topic_id(i)}_0_0_0_0_neutral.npz")["logp"]
            .double()
            .exp()
            for i in dev["ids"]
        ]
    )
    w["baseline_p"] = neutral.mean(0)
    w["neutral_mean"] = (
        torch.cat((neutral, (1 - neutral.sum(-1, keepdim=True)).clamp_min(0)), -1)
        .sqrt()
        .flatten(1)
        .mean(0)
    )
    return w, info


def predictions(data, w, info, d, target):
    xx = {k: delta(data[k])[:, d].flip([1]) for k in ("net", "clr", *BASES)}
    out = {}
    for k in (*xx, "combined"):
        keys = info[DIMS[d]]["targets"][target]["combined_keys"] if k == "combined" else [k]
        xx0 = apply_spec(xx, keys, w[f"{d}_{target}_{k}_s"])
        out[k] = xx0 @ w[f"{d}_{target}_{k}_w"]
    out["zero"] = torch.zeros_like(out["net"])
    return out


def simultaneous(values, coverage=0.95):
    # Only for a genuine shared set of whole topic families, one column per endpoint.
    x = tensor(values)
    n = len(x)
    if n < 2:
        return []
    gen = torch.Generator(device=GPU).manual_seed(SEED)
    draws = torch.randint(n, (10000, n), generator=gen, device=GPU)
    avg = x.mean(0)
    dist = x[draws].mean(1)
    sd = dist.std(0).clamp_min(1e-14)
    crit = ((dist - avg).abs() / sd).amax(1).quantile(coverage)
    return [
        dict(n=n, mean=float(v), lo=float(v - crit * s), hi=float(v + crit * s)) for v, s in zip(avg, sd)
    ]
