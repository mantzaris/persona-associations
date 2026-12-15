"""Independent primary scoring by explicit matrix products and binomial convolutions."""

from persona_associations.io import read_rows
from .common import *


def binom(n):
    k = torch.arange(n + 1, device=GPU, dtype=torch.float64)
    return (
        torch.lgamma(tensor(n + 1))
        - torch.lgamma(k + 1)
        - torch.lgamma(n - k + 1)
        - n * tensor(2.0).log()
    ).exp()


def tail(difference):
    weights = (2 * difference).round().long()
    n1 = int((weights.abs() == 1).sum())
    n2 = int((weights.abs() == 2).sum())
    wins = weights.clamp_min(0).sum()
    i = torch.arange(n1 + 1, device=GPU)[:, None]
    j = torch.arange(n2 + 1, device=GPU)[None, :]
    return float(
        (binom(n1)[:, None] * binom(n2)[None, :] * ((i + 2 * j) >= wins)).sum().clamp_max(1)
    )


def independent(laws, ref, method, fit):
    n = len(ref["a"])
    p = laws[..., :n].sqrt().reshape(len(laws), 2, 2, n, n)
    first, mode = method.split(".")
    matrix = ref["W_" + first]
    amp = (ref["a"] + 1e-4).pow(0.25) if mode == "neutral_gain" else torch.ones_like(ref["a"])
    all_margins = []
    for z, (s, t) in enumerate(ref["parts"]):
        assert not torch.isin(s, t).any()
        for r in (0, 1):
            x = (p[:, r, 0, s] - p[:, r, 1, s]) / amp[s]
            if first == "marginal":
                by_source = x.mean(-1, keepdim=True)
                forecast = (
                    matrix[z] @ by_source
                    + x.mean(-2, keepdim=True)
                    - by_source.mean(-2, keepdim=True)
                )
            else:
                forecast = matrix[z] @ x
            forecast = forecast * amp[t] * fit["scales"][method]
            # Expand dot products as a difference between the two candidate positive laws.
            a = (forecast * p[:, 1 - r, 0, t]).sum((-1, -2))
            b = (forecast * p[:, 1 - r, 1, t]).sum((-1, -2))
            all_margins.append((a - b) / (len(s) * n))
    return torch.stack(all_margins).mean(0)


def run(args, device):
    main = read(OUT / "primary.json")
    tests = []
    results = {}
    for m in CFG["models"]:
        fit = read(OUT / "calibration" / (m + ".json"))
        ref = load_arrays(OUT / "calibration" / (m + ".npz"))
        fs = [f for f in read(DATA / "families.json") if f["split"] == "evaluation"]
        laws = []
        natural = []
        for f in fs:
            path = OUT / "core" / m / f["id"]
            rows = read(path.with_suffix(".json"))["rows"]
            assert [(x["wording"], x["arm"]) for x in rows] == [
                (r, a) for r in (0, 1) for a in ("AB", "BA")
            ]
            natural.append(
                all(
                    x["natural"]["ids"] == x["natural"]["expected"] and x["natural"]["stopped"]
                    for x in rows
                )
            )
            arr = load_arrays(path.with_suffix(".npz"))
            assert (arr["p"].sum(-1) + arr["bins"].sum(-1) - 1).abs().max() < 2e-12
            laws.append(arr["p"])
        p = torch.stack(laws)
        natural = tensor(natural, torch.bool)
        table = {
            (r["method"], r["family"]): r for r in read_rows(OUT / "tables" / (m + "_primary.csv"))
        }
        values = {}
        errs = {}
        for choice, k in fit["choices"].items():
            x = independent(p, ref, k, fit)
            gold = tensor([float(table[k, f["id"]]["margin"]) for f in fs])
            err = float((x - gold).abs().max())
            assert err < 1e-13, (m, k, err)
            floor = fit["floors"][k]
            acc = torch.where(x > floor, 1.0, torch.where(x < -floor, 0.0, 0.5)).double()
            assert acc.tolist() == [float(table[k, f["id"]]["accuracy"]) for f in fs]
            values[choice] = acc[natural]
            errs[k] = err
        graph = values["graph"]
        p1 = tail(graph - 0.5)
        pb = tail(graph - values["baseline"])
        pn = tail(graph - values["null"])
        observed = main[m]["populations"]["natural"]
        assert len(graph) == observed["n"]
        assert (
            max(
                abs(p1 - observed["h1"]["p"]),
                abs(pb - observed["h2"]["baseline"]["p"]),
                abs(pn - observed["h2"]["null"]["p"]),
            )
            < 1e-11
        )
        tests.extend((p1, max(pb, pn)))
        precision = read(OUT / "precision" / m / "N032.json")
        alt = load_arrays(OUT / "precision" / m / "N032.npz")["alternate"].unsqueeze(0)
        direct_precision = {}
        for name in fit["choices"].values():
            dm = float(independent(alt, ref, name, fit)[0])
            original = float(table[name, fs[0]["id"]]["margin"])
            eps = fit["floors"][name]
            direct_precision[name] = dict(
                error=abs(dm - original),
                floor=eps,
                original_orientation=1 if original > eps else -1 if original < -eps else 0,
                repeat_orientation=1 if dm > eps else -1 if dm < -eps else 0,
            )
        results[m] = dict(
            eligible=len(graph),
            max_margin_error=errs,
            h1=p1,
            h2_components=[pb, pn],
            practical=[
                float(graph.mean()) >= CFG["practical_h1"],
                min(float((graph - values[k]).mean()) for k in ("baseline", "null"))
                >= CFG["practical_h2"],
            ],
            precision=precision,
            repeat_scores=direct_precision,
        )
    raw = tensor(tests)
    order = raw.argsort(stable=True)
    adj = raw.clone()
    for j, ix in enumerate(order):
        adj[ix] = (raw[order[: j + 1]] * torch.arange(4, 3 - j, -1, device=GPU)).max().clamp_max(1)
    checked = []
    for i, (m, h) in enumerate((m, h) for m in CFG["models"] for h in ("h1", "h2")):
        row = main[m]["populations"]["natural"][h]
        practical = results[m]["practical"][0 if h == "h1" else 1]
        required = results[m]["eligible"] >= CFG["minimum_eligible"]
        assert practical == row["practical"] and required == row["minimum_n"]
        decision = float(adj[i]) <= 0.05 and practical and required
        assert abs(float(adj[i]) - row["adjusted_p"]) < 1e-10 and row["supported"] == decision
        checked.append(decision)
    put(
        OUT / "independent_audit.json",
        dict(
            physical_device=device["device_id"],
            models=results,
            holm=adj.tolist(),
            decisions=checked,
            scope="Independent ordered probability products and exact conditional binomial convolutions.",
        ),
    )
