"""Estimate preregistered effects on sealed new topic families. Numerical work stays on CUDA."""

from .common import *
from .design import DIMS, topic_id
from .inference import (
    block,
    delta,
    pair_acc,
    boot,
    predictions,
    BASES,
    safe_corr,
    simultaneous,
    finite_mean,
)
from . import geometry, memory, theory
from .material import CORE, canonical, valid_form


def adjusted(x):
    if x.numel() < 2:
        return boot(x)
    gen = torch.Generator(device=GPU).manual_seed(SEED)
    idx = torch.randint(len(x), (10000, len(x)), device=GPU, generator=gen)
    ends = x[idx].mean(1).quantile(tensor([0.05 / 12, 1 - 0.05 / 12])).tolist()
    return dict(
        n=len(x),
        mean=float(x.mean()),
        lo=ends[0],
        hi=ends[1],
        familywise_dimensions_and_primary_models=6,
    )


def sign_test(x):
    n = len(x)
    if not n:
        return None
    labels = torch.arange(1 << n, device=GPU)[:, None]
    signs = 2 * ((labels >> torch.arange(n, device=GPU)) & 1).double() - 1
    return float(((signs @ x).abs() >= x.sum().abs() - 1e-12).double().mean())


def distance_mask(ids, strict=False):
    ds = []
    for m in ("qwen", "phi"):
        cutoff = read(OUT / f"distance_{m}.json")["threshold"]
        ds.append(
            {
                (r["family"], r["cue"]): (
                    max(float(r["affirmative"]), float(r["reversed"])) < cutoff - 0.05
                    if strict
                    else r["distant"] == "True"
                )
                for r in read_rows(OUT / f"distance_{m}.csv")
            }
        )
    return tensor([[all(a[(topic_id(i), c)] for a in ds) for c in CORE] for i in ids], torch.bool)


def statistics(model, data, w, info, source=None):
    ids = data["ids"]
    mask = distance_mask(ids)
    strict = distance_mask(ids, True)
    M = len(read(OUT / "vocabulary.json")["targets"]) + 1
    out = {}
    rows = []
    deltas = delta(data["net"])
    yy = delta(data["beh"])
    for d, dim in enumerate(DIMS):
        z = deltas[:, d]
        direction = w[f"{d}_direction"]
        margin = z @ direction
        distant_margin = (
            z.reshape(len(ids), 2, len(CORE), M)
            * direction.reshape(len(CORE), M)
            * mask[:, None, :, None]
        ).sum((2, 3))
        strict_margin = (
            z.reshape(len(ids), 2, len(CORE), M)
            * direction.reshape(len(CORE), M)
            * strict[:, None, :, None]
        ).sum((2, 3))
        accuracy = pair_acc(margin).mean(1)
        valid = data["eligible"][:, d]
        label = predictions(data, w, info, d, "label")
        beh = predictions(data, w, info, d, "behavior")
        lb = info[dim]["targets"]["label"]["best"]
        bb = info[dim]["targets"]["behavior"]["best"]
        label_delta = ((1 - label[lb]).square() - (1 - label["combined"]).square()).mean(1)
        behavior_delta = ((yy[:, d] - beh[bb]).square() - (yy[:, d] - beh["combined"]).square()).mean(1)
        gain_zero = (yy[:, d].square() - (yy[:, d] - beh["net"]).square()).mean(1)
        results = dict(
            accuracy=boot(accuracy[valid]),
            adjusted=adjusted(accuracy[valid]),
            supplied=boot(accuracy),
            projection=boot(margin.mean(1)[valid]),
            sign_flip_p=sign_test(margin.mean(1)[valid]),
            distant_accuracy=boot(pair_acc(distant_margin).mean(1)[valid & mask.any(1)]),
            strict_distant_accuracy=boot(pair_acc(strict_margin).mean(1)[valid & strict.any(1)]),
            strict_distant_pairs=int(strict.sum()),
            clr_accuracy=boot(pair_acc(delta(data["clr"])[:, d] @ w[f"{d}_clrdir"]).mean(1)[valid]),
            lexical_increment=boot(label_delta[valid]),
            network_behavior_over_zero=boot(gain_zero[valid]),
            combined_behavior_over_best=boot(behavior_delta[valid]),
            behavior=boot(yy[:, d].mean(1)[valid]),
            recognition=boot(delta(data["check"])[:, d].mean(1)[valid]),
            direct_accuracy=boot(
                (
                    0.5
                    * (
                        (data["check"][:, d, :, 1] > 0.5).double()
                        + (data["check"][:, d, :, 0] < 0.5).double()
                    )
                ).mean(1)[valid]
            ),
            behavior_baseline=bb,
            label_baseline=lb,
            choice_flips=finite_mean(data["flip"][:, d, :, :, 1:]),
            cross_wording=boot(
                pair_acc(torch.stack([z[:, 1 - r] @ w[f"{d}_template{r}"] for r in range(2)], 1)).mean(
                    1
                )[valid]
            ),
            independent_halves=[],
            label_baselines={},
            behavior_losses={},
        )
        for k, v in label.items():
            results["label_baselines"][k] = boot(pair_acc(v).mean(1)[valid])
        for k, v in beh.items():
            results["behavior_losses"][k] = boot((v - yy[:, d]).square().mean(1)[valid])
        for half in (0, 1):
            sub = z.reshape(len(ids), 2, -1, M)[:, :, half::2].flatten(2)
            results["independent_halves"].append(
                boot(pair_acc(sub @ w[f"{d}_dirhalf{half}"]).mean(1)[valid])
            )
        cv = info[dim]
        manip = cv["development"]["check_pass"] and cv["validation"]["check_pass"]
        reliable = cv["development"]["behavior_pass"] and cv["validation"]["behavior_pass"]
        results["manipulation_gate"] = manip
        results["behavior_gate"] = reliable
        lower = results["adjusted"]["lo"]
        acc = results["accuracy"]["mean"]
        results["direction_pass"] = bool(
            manip
            and lower is not None
            and lower > 0.5
            and acc >= 0.65
            and results["sign_flip_p"] <= 0.05 / 6
        )
        results["increment_pass"] = bool(
            results["direction_pass"] and (results["lexical_increment"]["lo"] or -1) > 0
        )
        base_loss = results["behavior_losses"][bb]["mean"]
        results["behavior_pass"] = bool(
            reliable
            and manip
            and (results["network_behavior_over_zero"]["lo"] or -1) > 0
            and (results["combined_behavior_over_best"]["lo"] or -1) > 0
            and results["combined_behavior_over_best"]["mean"] >= 0.05 * base_loss
        )
        for i, f in enumerate(ids):
            rows.append(
                dict(
                    model=model,
                    training=source or model,
                    family=topic_id(f),
                    dimension=dim,
                    natural=bool(valid[i]),
                    paired_accuracy=float(accuracy[i]),
                    projection=float(margin[i].mean()),
                    rw0=float(margin[i, 0]),
                    rw1=float(margin[i, 1]),
                    behavior_change=float(yy[i, d].mean()),
                    label_gain=float(label_delta[i]),
                    behavior_gain=float(behavior_delta[i]),
                    distant_cues=int(mask[i].sum()),
                )
            )
        out[dim] = results
    return out, rows


def structure(data, w):
    z = delta(data["net"])
    x = z[:, :, 0]
    y = z[:, :, 1]

    def mse(x):
        return x.square().mean((1, 2))

    null = (mse(x) + mse(y)) / 2
    results = {}
    losses = {}
    for key, basis in (("rank4", w["svd"]), ("random4", w["random"])):
        pred = (x @ basis.T) @ basis
        back = (y @ basis.T) @ basis
        loss = (mse(pred - y) + mse(back - x)) / 2
        losses[key] = loss
        results[key] = boot(1 - loss / null.clamp_min(1e-16))
    results["rank4_over_random"] = boot((losses["random4"] - losses["rank4"]) / null.clamp_min(1e-16))
    results["full_repeat"] = boot(1 - mse(x - y) / null.clamp_min(1e-16))
    s = w["sing"].square()
    q = s / s.sum().clamp_min(1e-16)
    results["development_effective_rank"] = float(torch.exp(-torch.special.xlogy(q, q).sum()))
    results["development_rank4_fraction"] = float(q[:4].sum())
    zunit = torch.nn.functional.normalize(x, dim=-1) * torch.nn.functional.normalize(y, dim=-1)
    results["cross_rewrite_cosine"] = boot(zunit.sum(-1).mean(1))
    p = data["logp"].exp()
    mass = p.sum(-1)
    dp = delta(p)
    cond = theory.closure(p)
    results["captured_mass"] = boot(mass.mean((1, 2, 3, 4)))
    results["leader_unchanged"] = boot(
        (p[:, :, :, 0].argmax(-1) == p[:, :, :, 1].argmax(-1)).double().mean((1, 2, 3))
    )
    results["directed_change_rms"] = boot(dp.square().mean((1, 2, 3, 4)).sqrt())
    results["conditional_entropy"] = boot((-torch.special.xlogy(cond, cond).sum(-1)).mean((1, 2, 3, 4)))
    results["effective_neighbors"] = boot(
        (-torch.special.xlogy(cond, cond).sum(-1)).exp().mean((1, 2, 3, 4))
    )
    positions = delta(data["positions"]).norm(dim=-1).mean((1, 2))
    results["position_displacement"] = {
        k: [boot(positions[:, l, j]) for l in range(4)]
        for j, k in enumerate(("context", "question", "answer", "terminator"))
    }
    cued = delta(data["cues"]).norm(dim=-1).mean((1, 2, 4))
    results["cue_position_displacement"] = {
        k: [boot(cued[:, l, j]) for l in range(4)]
        for j, k in enumerate(("cue_token", "assistant_prefix", "response_token"))
    }
    dirs = torch.stack([w[f"{d}_direction"] for d in range(3)])
    results["direction_cosines"] = (dirs @ dirs.T).tolist()
    # A positive product counts movement that recurs under opposite wording at the same cue.
    energy = (dp[:, :, 0] * dp[:, :, 1]).mean((1, 3))
    effects = simultaneous(energy)
    avg = p.mean((0, 1, 2, 3))
    avgmass = avg.sum(1)
    base = avg / avgmass[:, None].clamp_min(1e-14)
    entropy = -torch.special.xlogy(base, base).sum(1)
    design = torch.stack((torch.ones_like(avgmass), avg.amax(1), avgmass, entropy), 1)
    beta = torch.linalg.solve(
        design.T @ design + torch.eye(4, device=GPU, dtype=design.dtype) * 1e-10,
        design.T @ energy.mean(0)[:, None],
    )
    residual = energy.mean(0) - (design @ beta).flatten()
    results["cue_sensitivity"] = [
        dict(cue=c, recurrence=e, adjusted_excess=float(a), mass=float(m))
        for c, e, a, m in zip(CORE, effects, residual, avgmass)
    ]
    return results


def norms(data, model):
    v = read(OUT / "vocabulary.json")
    out = {}
    path = OUT / f"events_{model}.json"
    reg = read(path)["events"]
    exact = {tuple(seq) for w in v["targets"] for seq in reg[w]}
    for k in ("free", "sampled"):
        groups = []
        for m in data["meta"]:
            cs = []
            for c, z in zip(CORE, m[k]):
                word = canonical(z["text"])
                ok = z["stop"] and valid_form(word)
                cs.append(
                    [
                        ok,
                        ok and word in v["union"],
                        ok and word in v["targets"],
                        ok and word in read_old,
                        ok and z["text"] in v["surfaces"].get(word, []),
                        tuple(z["ids"]) in exact,
                    ]
                )
            groups.append(cs)
        table = tensor(groups).reshape(len(data["ids"]), 3, 2, 2, len(CORE), 6).mean((1, 2, 3, 4))
        out[k] = {
            v: boot(table[:, j])
            for j, v in enumerate(("valid", "union", "scored", "old", "seen_surface", "exact_event"))
        }
    return out


read_old = set(read(P2 / "panel.json")[:32])


def run(opts, device):
    frozen = read(OUT / "frozen_models.json")
    allout = {}
    families = []
    georows = []
    traces = []
    timechecks = []
    for m in ("qwen", "phi", "nemo"):
        ids = range(12, 20 if m == "nemo" else 28)
        data = block(m, ids)
        w = load_arrays(OUT / "fits" / (m + ".npz"))
        info = frozen["models"][m]
        own, records = statistics(m, data, w, info)
        families += records
        other = "phi" if m == "qwen" else "qwen"
        otherw = load_arrays(OUT / "fits" / (other + ".npz"))
        # Only output/lexical dimensions are aligned across model families.
        cross = {
            d: boot(
                pair_acc(delta(data["net"])[:, j] @ otherw[f"{j}_direction"]).mean(1)[
                    data["eligible"][:, j]
                ]
            )
            for j, d in enumerate(DIMS)
        }
        geom, geo = geometry.evaluate(data, w)
        georows.extend(dict(model=m, **r) for r in geo)
        main = dict(
            primary=own,
            cross_model=cross,
            structure=structure(data, w),
            geometry=geom,
            free=norms(data, m),
        )
        sq = torch.stack([w[f"{i}_direction"] for i in range(3)]).T
        oth = torch.stack([otherw[f"{i}_direction"] for i in range(3)]).T
        q1 = torch.linalg.qr(sq, mode="reduced").Q
        q2 = torch.linalg.qr(oth, mode="reduced").Q
        main["cross_model_principal_angles_degrees"] = (
            torch.linalg.svdvals(q1.T @ q2).clamp(0, 1).acos().rad2deg().tolist()
        )
        if m != "nemo":
            for tag, kind, ai in (("second_anchor", "ordinary", 1), ("shuffled", "shuffle", 0)):
                sub = block(m, range(12, 16), ai, kind)
                main[tag], _ = statistics(m, sub, w, info)
            main["time"] = {}
            for kind in ("ordinary", "perspective"):
                fit = frozen["memory"][m + "_" + kind]["fits"]
                out, checks, forecasts = memory.evaluate(m, kind, range(6, 14), fit)
                main["time"][kind] = out
                traces += forecasts
                timechecks.extend(dict(model=m, kind=kind, **r) for r in checks)
        allout[m] = main
        print("analyzed", m, flush=True)
    put(OUT / "findings.json", allout)
    write_rows(OUT / "family_estimates.csv", families)
    write_rows(OUT / "geometry_families.csv", georows)
    write_rows(OUT / "time_families.csv", timechecks)
    dump_gz(OUT / "forecasts.csv.gz", traces)
    from .secondary import run as secondary

    secondary(device)
