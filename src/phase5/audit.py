"""Independent arithmetic for the four decisions and checks on whole-family permutation exchangeability."""

from phase4.audit import exact_tail
from .common import *
from .design import CFG, PRIMARY
from .inference import stratify, summary
from .cohort import Family


def run(args, device):
    main = read(OUT / "primary.json")
    allfs = read(DATA / "families.json")[16:]
    out = {}
    raw = []
    for m in ("qwen", "phi"):
        ms = []
        ds = []
        fs = []
        mass_errors = []
        nrows = 0
        for f in allfs:
            g = Family(m, f)
            p = g.arr["p"]
            b = g.arr["bins"]
            assert p.min() >= 0 and b.min() >= -2e-12
            mass_errors.append((p.sum(-1) + b.sum(-1) - 1).abs().max())
            nrows += len(p)
            if not g.eligible():
                continue
            row = g.get()
            z = torch.cat((row, 1 - row.sum(-1, keepdim=True)), -1).clamp_min(0).sqrt()

            # Direct distances from the square-root affinity, independently of the score decomposition.
            def hh(u, v):
                return 1 - (u * v).sum(-1).mean()

            a, b, c, d = z[0, 0], z[0, 1], z[1, 0], z[1, 1]
            ms.append(hh(a, d) + hh(b, c) - hh(a, c) - hh(b, d))
            ds.append(
                torch.stack(
                    [torch.stack([hh(v[u], v[w]) for u in range(4) for w in range(u + 1, 4)]) for v in z]
                )
            )
            fs.append(f)
        margins = torch.stack(ms)
        data = torch.stack(ds)
        h1 = exact_tail(margins)
        observed = []
        mismatch = []
        ng = CFG["permutations"]
        simulation = torch.zeros(ng, device=GPU, dtype=torch.double)
        gen = rng(235)
        groups = stratify(fs)
        for indices in groups:
            x = data[indices, 0]
            y = data[indices, 1]
            x = x - x.mean(-1, keepdim=True)
            y = y - y.mean(-1, keepdim=True)
            pair = torch.einsum("ik,jk->ij", x, y) / (
                x.norm(dim=1)[:, None] * y.norm(dim=1)[None, :]
            ).clamp_min(1e-30)
            n = len(indices)
            di = torch.arange(n, device=GPU)
            perms = torch.rand(ng, n, device=GPU, dtype=torch.double, generator=gen).argsort(-1)
            for j in range(n):
                simulation += pair[j, perms[:, j]]
            observed.extend(pair.diag().tolist())
            mismatch.extend(((pair.sum(1) - pair.diag()) / (n - 1)).tolist())
        v = tensor(observed)
        pperm = float((1 + (simulation >= v.sum() - 1e-12).sum(dtype=torch.double)) / (1 + ng))
        hsign = exact_tail(v)
        h2 = max(pperm, hsign)
        main1 = main[m]["natural"]["h1"]
        main2 = main[m]["natural"]["h2"]
        errors = [
            abs(float(margins.mean()) - main1["margin"]["mean"]),
            abs(main1["p"] - h1),
            abs(main2["permutation_p"] - pperm),
            abs(main2["p"] - h2),
            abs(float(v.mean() - tensor(mismatch).mean()) - main2["gain"]["mean"]),
        ]
        assert max(errors) < 2e-10, (m, errors)
        out[m] = dict(
            errors=errors,
            eligible=len(ms),
            eligible_geometry=len(v),
            conservation=float(torch.stack(mass_errors).max()),
            histories=nrows,
            raw=[h1, h2],
            permutation_p=pperm,
            geometry_sign_p=hsign,
        )
        raw.extend([h1, h2])
    ordering = tensor(raw).argsort(stable=True).tolist()
    adj = [0.0] * 4
    floor = 0.0
    for i, j in enumerate(ordering):
        floor = max(floor, (4 - i) * raw[j])
        adj[j] = min(1.0, floor)
    expected = [main[m]["decisions"][h]["holm"] for m in ("qwen", "phi") for h in ("H1", "H2")]
    assert max(abs(x - y) for x, y in zip(adj, expected)) < 2e-10
    put(OUT / "independent_audit.json", dict(models=out, holm=adj, device=device))
