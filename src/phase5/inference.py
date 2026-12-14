"""Four gated primary decisions with exact binomial tails and within-design permutations."""

from collections import defaultdict
from .cohort import Family
from .design import CFG
from .decoding import unit, evaluate
from .common import *


def summary(x, offset=0):
    x = tensor(x).flatten()
    n = len(x)
    if not n:
        return dict(n=0, mean=None, lo=None, hi=None, loo=None)
    draws = torch.randint(
        n, (CFG["bootstrap"], n), device=GPU, generator=rng(65 + offset)
    )
    ci = x[draws].mean(1).quantile(tensor([0.025, 0.975]))
    loo = (x.sum() - x) / (n - 1) if n > 1 else x
    return dict(
        n=n,
        mean=float(x.mean()),
        lo=float(ci[0]),
        hi=float(ci[1]),
        loo=[float(loo.min()), float(loo.max())],
    )


def exact(x):
    x = tensor(x)
    x = x[x != 0]
    n = len(x)
    wins = int((x > 0).sum())
    k = torch.arange(wins, n + 1, device=GPU, dtype=torch.double)
    val = (
        (
            torch.lgamma(tensor(n + 1))
            - torch.lgamma(k + 1)
            - torch.lgamma(n - k + 1)
            - n * tensor(2.0).log()
        )
        .exp()
        .sum()
        .clamp_max(1)
    )
    return dict(n=n, wins=wins, p=float(val))


def stratify(fs):
    groups = defaultdict(list)
    for i, f in enumerate(fs):
        groups[(f["index"] % 16, f["domains"][0] == f["domains"][1])].append(i)
    return [i for i in groups.values() if len(i) > 1]


def geometry(ds, fs):
    groups = stratify(fs)
    g = rng(235)
    gb = rng(236)
    total = sum(map(len, groups))
    t = CFG["permutations"]
    b = CFG["bootstrap"]
    null = torch.zeros(t, device=GPU, dtype=torch.double)
    boot = torch.zeros(b, device=GPU, dtype=torch.double)
    observed = []
    miss = []
    keep = []
    remove = []
    for ii in groups:
        z = ds[ii]
        matrix = unit(z[:, 0]) @ unit(z[:, 1]).T
        n = len(ii)
        ix = torch.arange(n, device=GPU)
        real = matrix.diag()
        different = (matrix.sum(1) - real) / (n - 1)
        observed.extend(real.tolist())
        miss.extend(different.tolist())
        keep += ii
        off = matrix.sum() - real.sum()
        if n == 2:
            remove.extend((j, 2, float(real.sum() - off)) for j in ii)
        else:
            after = (off - (matrix.sum(1) - real) - (matrix.sum(0) - real)) / (n - 2)
            correction = real + off * -1 / (n - 1) + after
            remove.extend((j, 1, float(val)) for j, val in zip(ii, correction))
        perms = torch.rand(t, n, device=GPU, generator=g, dtype=torch.double).argsort(1)
        null += matrix[ix, perms].sum(1)
        # Paired U-statistic bootstrap. Distinct sampled slots may repeat the same original family.
        draws = torch.randint(n, (b, n), device=GPU, generator=gb)
        tab = matrix[draws[:, :, None], draws[:, None, :]]
        cross = (tab.sum((1, 2)) - real[draws].sum(1)) / (n - 1)
        boot += real[draws].sum(1) - cross
    x = tensor(observed)
    y = tensor(miss)
    if total == 0:
        return dict(
            n=0,
            p=1.0,
            permutation_p=1.0,
            positive_p=1.0,
            matched=summary([]),
            mismatch=summary([]),
            gain=summary([]),
        )
    p = float((1 + (null >= x.sum() - 1e-12).sum(dtype=torch.double)) / (t + 1))
    positive = exact(x)["p"]
    gain = summary(x - y)
    # Centered basic bootstrap counters the finite-stratum diagonal contamination of the empirical plug-in.
    diff = x.mean() - y.mean()
    bt = boot / total
    ci = diff - (bt - bt.mean()).quantile(tensor([0.975, 0.025]))
    gain.update(lo=float(ci[0]), hi=float(ci[1]))
    deleted = [
        (fs[j]["id"], float((diff * total - delta) / (total - lost)))
        for j, lost, delta in remove
        if total > lost
    ]
    if deleted:
        ordered = sorted(deleted, key=lambda item: item[1])
        gain.update(
            loo=[ordered[0][1], ordered[-1][1]],
            influential_ids=[ordered[0][0], ordered[-1][0]],
        )
    return dict(
        n=total,
        p=max(p, positive),
        permutation_p=p,
        positive_p=positive,
        matched=summary(x),
        mismatch=summary(y),
        gain=gain,
        common_groups=[len(i) for i in groups],
        matched_ids=[fs[i]["id"] for i in keep],
        null_interval=(null / total).quantile(tensor([0.025, 0.975])).tolist(),
    )


def primary(cohort, natural):
    cohort = [g for g in cohort if not natural or g.eligible()]
    if not cohort:
        return dict(
            h1=dict(**exact([]), accuracy=summary([]), margin=summary([])),
            h2=geometry(torch.empty((0, 2, 6), device=GPU), []),
            ids=[],
        )
    ps = torch.stack([g.get() for g in cohort])
    ds = upper(rdm(ps))
    margins = torch.stack([decomposition(p[:, :2]).sum() for p in ps])
    acc = (margins.sign() + 1) / 2
    h1 = exact(margins)
    h1["accuracy"] = summary(acc)
    h1["margin"] = summary(margins)
    geom = geometry(ds, [g.f for g in cohort])
    return dict(h1=h1, h2=geom, ids=[g.f["id"] for g in cohort])


def run(args, device):
    fs = [f for f in read(DATA / "families.json") if f["split"] == "evaluation"]
    results = {}
    tests = []
    for m in ("qwen", "phi", "nemo"):
        subjects = [
            Family(m, f) for f in (fs[: CFG["nemo_families"]] if m == "nemo" else fs)
        ]
        results[m] = {
            k: primary(subjects, natural)
            for k, natural in (("natural", True), ("supplied", False))
        }
        if m != "nemo":
            tests.extend(
                [results[m]["natural"]["h1"]["p"], results[m]["natural"]["h2"]["p"]]
            )
    adj = holm(tests)
    for j, m in enumerate(("qwen", "phi")):
        res = results[m]["natural"]
        results[m]["decisions"] = {}
        for h in (0, 1):
            z = res["h" + str(h + 1)]
            p = adj[j * 2 + h]
            gates = z["n"] >= CFG["minimum_primary"] and (
                z["accuracy"]["mean"] >= 0.6
                if h == 0
                else z["matched"]["mean"] > 0 and z["gain"]["mean"] > 0
            )
            results[m]["decisions"][f"H{h + 1}"] = dict(
                raw=z["p"],
                holm=p,
                meets_gates=bool(gates),
                confirmed=bool(gates and p <= 0.05),
            )
    put(OUT / "primary.json", results)
