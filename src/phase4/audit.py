"""Second implementation of all six decisions, including raw temporal predictions and sign tails."""

from .common import *
from .cohort import Family, history_features
from .design import LAGS


def exact_tail(values):
    v = torch.as_tensor(values, dtype=torch.double, device=GPU)
    v = v[v != 0]
    n = len(v)
    k = int((v > 0).sum())
    if not n:
        return 1.0
    # Pascal's recurrence is independent of the primary log-gamma implementation.
    law = torch.ones(1, dtype=torch.double, device=GPU)
    for _ in range(n):
        z = torch.zeros(1, dtype=law.dtype, device=GPU)
        law = (torch.cat((law, z)) + torch.cat((z, law))) / 2
    return float(law[k:].sum())


def audit(args, device):
    from .rank_verification import verify

    verify(device)
    result = read(OUT / "findings.json")
    cal = read(OUT / "calibration.json")["models"]
    features = history_features()
    order = []
    pvalues = []
    receipt = {}
    for m in ("qwen", "phi", "nemo"):
        fit = load_arrays(OUT / "fits" / (m + ".npz"))
        names = cal[m]["forecast"]["selected"]
        h1 = []
        h2 = []
        persist = []
        beat_copy = []
        beat_schedule = []
        worst = 0
        for f in families("evaluation", m):
            g = Family(m, f)

            def law(arm, r=0, lag=8):
                p = g.arrays["p"][g.ix(arm, r, lag)]
                return torch.cat((p, 1 - p.sum(-1, keepdim=True)), dim=-1)

            def dist(a, b):
                return (a - b).abs().sum(-1).mean() / 2

            def half(a, b):
                return 1 - (a.sqrt() * b.sqrt()).sum(-1).mean()

            if g.eligible():
                pair = [
                    (law("AB", r), law("BA", r), law("within0", r), law("within1", r)) for r in (0, 1)
                ]
                h1.append(
                    torch.stack([dist(a, b) - dist(c, d) for a, b, c, d in pair]).mean()
                    - cal[m]["precision"]["allowance"]
                    - 0.002
                )
                a, b = pair[0][:2]
                c, d = pair[1][:2]
                h2.append(half(a, d) + half(b, c) - half(a, c) - half(b, d))
            if ("AB", 0, 64, g.ai, g.pr, "standard") not in g.lookup:
                continue
            if g.good(("AB", "BA", "within0", "within1"), 0, 16):
                persist.append(
                    dist(law("AB", 0, 16), law("BA", 0, 16))
                    - dist(law("within0", 0, 16), law("within1", 0, 16))
                    - cal[m]["precision"]["allowance"]
                )
            if not all(g.good(("AB", "BA"), 0, t) for t in LAGS):
                continue
            y = torch.stack([(law("AB", 0, t).sqrt() - law("BA", 0, t).sqrt()).flatten() for t in LAGS])
            t = tensor(LAGS)
            if names["checkpoint"] == "damp_two_1_8":
                shape = (torch.exp2(-t) + torch.exp2(-t / 8)) / 2
            elif names["checkpoint"] == "damp_exp_1":
                shape = torch.exp2(-t)
            else:
                raise ValueError(names)
            gain = torch.where(shape[:-1] > 1e-12, shape[1:] / shape[:-1].clamp_min(1e-12), 0)
            pred = y[:-1] * gain[:, None]
            if names["schedule"] == "zero":
                sched = torch.zeros_like(pred)
            elif names["schedule"] == "power_2.0":
                z = features[f["id"], 0, "AB"]["full"] - features[f["id"], 0, "BA"]["full"]
                gen = torch.Generator(device=GPU).manual_seed(SEED + 17)
                projector = torch.randn(len(z), 6, generator=gen, device=GPU, dtype=torch.double)
                x = torch.cat((tensor([1.0]), (z @ projector) / fit["xscale"]))
                amplitude = x @ fit["s_power_2.0"]
                sched = amplitude[None, :] / (1 + t[1:, None]).square()
            else:
                raise ValueError(names)
            loss = (y[1:] - pred).square().mean()
            beat_copy.append((y[1:] - y[:-1]).square().mean() - loss)
            beat_schedule.append((y[1:] - sched).square().mean() - loss)
        groups = [h1, h2, persist, beat_copy, beat_schedule]
        values = [torch.stack(v) for v in groups]
        expected = [result[m]["H1_centered"], result[m]["H2_matching"], *result[m]["H3_components"]]
        errors = [abs(float(v.mean()) - r["mean"]) for v, r in zip(values, expected)]
        tails = [exact_tail(v) for v in values]
        raw = [
            tails[0] if len(h1) >= 24 else 1.0,
            tails[1] if len(h2) >= 24 and float((values[1] > 0).double().mean()) >= 0.6 else 1.0,
            max(tails[2:]) if min(len(v) for v in values[2:]) >= 12 else 1.0,
        ]
        worst = max(abs(a - b) for a, b in zip(raw, result[m]["raw_p"]))
        assert max(errors) < 1e-12 and worst < 2e-12, (m, errors, raw)
        receipt[m] = dict(
            counts=[len(v) for v in values],
            absolute_mean_errors=errors,
            raw_p=raw,
            raw_p_max_error=worst,
        )
        if m != "nemo":
            for j, v in enumerate(raw):
                order.append((m, f"H{j + 1}"))
                pvalues.append(v)
    raw = tensor(pvalues)
    indices = raw.argsort(stable=True)
    earlier = tensor(0.0)
    for rank, i in enumerate(indices.tolist()):
        earlier = torch.maximum(earlier, raw[i] * (len(raw) - rank)).clamp_max(1.0)
        m, h = order[i]
        correct = result[m]["decisions"][h]
        assert (
            abs(float(earlier) - correct["holm_p"]) < 2e-12
            and (float(earlier) <= 0.05) == correct["qualified"]
        )
        receipt[m].setdefault("independent_Holm", {})[h] = float(earlier)
    put(
        OUT / "independent_hypotheses.json",
        dict(device=device["device"], models=receipt, all_six_decisions_agree=True),
    )
    print("All six independently reconstructed decisions agree.", receipt, flush=True)
