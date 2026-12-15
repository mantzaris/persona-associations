"""Frozen reference topology, graph competitors, weighted nulls and disjoint cue operators."""

from .common import *


def eye(n):
    return torch.eye(n, device=GPU, dtype=torch.float64)


def unit(x):
    return torch.nn.functional.normalize(x, dim=-1, eps=1e-30)


def normalized(w):
    den = w.sum(-1, keepdim=True)
    return torch.where(den > 1e-25, w / den.clamp_min(1e-25), torch.ones_like(w) / w.shape[-1])


def no_self(a):
    return a * (1 - eye(a.shape[-1]))


def cluster(x, k, offset):
    """Seeded farthest-point initialization and Lloyd iteration on the GPU."""
    n = len(x)
    g = generator(offset)
    first = int(torch.randint(n, (1,), device=GPU, generator=g))
    chosen = [first]
    nearest = (x - x[first]).square().sum(1)
    for _ in range(1, k):
        j = int(nearest.argmax())
        chosen.append(j)
        nearest = torch.minimum(nearest, (x - x[j]).square().sum(1))
    centers = x[chosen]
    old = None
    for _ in range(60):
        distances = torch.cdist(x, centers)
        groups = distances.argmin(1)
        if old is not None and torch.equal(groups, old):
            break
        old = groups
        membership = torch.nn.functional.one_hot(groups, k).to(x.dtype)
        counts = membership.sum(0)
        centers = torch.where(
            counts[:, None] > 0, (membership.T @ x) / counts[:, None].clamp_min(1), centers
        )
    return groups


def communities(a, k, method, offset=0):
    w = no_self(a)
    strength = w.sum(1)
    if method == "directed":
        b = w - strength[:, None] * w.sum(0)[None, :] / w.sum()
        mat = (b + b.T) / 2
    else:
        sym = (w + w.T) / 2
        d = sym.sum(1).clamp_min(1e-25).rsqrt()
        mat = d[:, None] * sym * d[None, :]
    _, v = torch.linalg.eigh(mat)
    return cluster(unit(v[:, -k:]), k, offset)


def adjusted_rand(x, y):
    k = int(max(x.max(), y.max())) + 1
    tab = torch.bincount(x * k + y, minlength=k * k).reshape(k, k).double()
    choose = lambda z: (z * (z - 1) / 2).sum()
    t = choose(tab)
    a = choose(tab.sum(0))
    b = choose(tab.sum(1))
    den = len(x) * (len(x) - 1) / 2
    ex = a * b / den
    return (t - ex) / ((a + b) / 2 - ex).clamp_min(1e-25)


def balanced_nulls(a, count=24):
    """Shuffled positive off-diagonal weights with iterative raking to both directed strengths."""
    a = no_self(a)
    n = len(a)
    mask = ~torch.eye(n, device=GPU, dtype=torch.bool)
    original = a[mask]
    assert (original > 0).all()
    g = generator(191)
    permutation = torch.rand(count, len(original), device=GPU, generator=g).argsort(1)
    mats = a.new_zeros(count, n, n)
    mats[:, mask] = original[permutation]
    row = a.sum(1)
    col = a.sum(0)
    for step in range(12000):
        mats = mats * (row[None, :, None] / mats.sum(2, keepdim=True).clamp_min(1e-200))
        mats = mats * (col[None, None, :] / mats.sum(1, keepdim=True).clamp_min(1e-200))
        if step % 32 == 0 and float((mats.sum(2) - row).abs().max()) < 2e-11:
            break
    er = float((mats.sum(2) - row).abs().max())
    ec = float((mats.sum(1) - col).abs().max())
    assert (
        er < 2e-10
        and ec < 2e-10
        and (mats[:, mask] > 0).all()
        and not mats.diagonal(dim1=1, dim2=2).any()
    )
    hist = (mats[:, mask].sort(1).values - original.sort().values).abs().mean(1)
    return mats, dict(
        graphs=count,
        iterations=step + 1,
        max_out_error=er,
        max_in_error=ec,
        directed_density=1.0,
        diagonal=0.0,
        mean_sorted_weight_absolute_displacement=float(hist.mean()),
    )


def partitions(n):
    gen = generator(57)
    parts = []
    for _ in range(4):
        ix = torch.randperm(n, generator=gen, device=GPU)
        a, b = ix.chunk(2)
        parts.extend((torch.stack((a, b)), torch.stack((b, a))))
    return torch.stack(parts)


def top_kernel(values, k=5):
    idx = values.argsort(dim=-1, descending=True, stable=True)[..., :k]
    out = torch.zeros_like(values).scatter(-1, idx, values.gather(-1, idx).clamp_min(0))
    return normalized(out)


def weights(method, ref, part, topology=None, group=None):
    s, t = part
    a = ref["a"] if topology is None else topology
    w = no_self(a)
    n = len(a)
    if method in ("blend", "semantic_blend", "profile_blend"):
        base = {"blend": "out", "semantic_blend": "semantic", "profile_blend": "profile"}[method]
        local = weights(base, ref, part, topology, group)
        return 0.5 * local + 0.5 / len(s)
    if method == "out":
        return normalized(w[t][:, s])
    if method == "in":
        return normalized(w.T[t][:, s])
    if method == "two":
        walk = normalized(w)
        return normalized((walk @ walk)[t][:, s])
    if method == "diffusion":
        walk = normalized(w)
        return normalized(torch.linalg.solve(eye(n) - 0.7 * walk, eye(n))[t][:, s].clamp_min(0))
    if method == "harmonic":
        b = (w + w.T) / 2
        lap = b.sum(1).diag() - b
        lam = 0.05 * b.sum(1).mean().clamp_min(1e-15)
        # Solve on every unknown node, including unavailable probes outside the scored targets.
        if len(s) + len(t) == n:
            return torch.linalg.solve(lap[t][:, t] + lam * eye(len(t)), b[t][:, s])
        ids = torch.arange(n, device=GPU)
        unknown = ids[~torch.isin(ids, s)]
        interpolation = torch.linalg.solve(
            lap[unknown][:, unknown] + lam * eye(len(unknown)), b[unknown][:, s]
        )
        return interpolation[torch.searchsorted(unknown, t)]
    if method == "community":
        comm = ref["comm"] if group is None else group
        return normalized((comm[t, None] == comm[s][None, :]).double())
    if method == "uniform":
        return torch.ones(len(t), len(s), device=GPU, dtype=a.dtype) / len(s)
    if method == "zero":
        return torch.zeros(len(t), len(s), device=GPU, dtype=a.dtype)
    if method == "semantic":
        return top_kernel(((ref["emb"][t] @ ref["emb"][s].T) + 1) / 2)
    if method == "profile":
        return top_kernel(unit(a.sqrt())[t] @ unit(a.sqrt())[s].T)
    if method == "random":
        kernel = torch.rand(n, n, device=GPU, generator=generator(713), dtype=a.dtype)
        return top_kernel(kernel[t][:, s])
    if method in ("marginal", "nuisance"):
        row = a.sum(1)
        col = a.sum(0)
        law = torch.cat((a, (1 - row)[:, None].clamp_min(0)), 1)
        ent = -torch.special.xlogy(law, law).sum(1)
        if method == "nuisance":
            v = torch.stack((row, col, ent, a.diag(), ref["freq"].log1p()), 1)
            v = (v - v.mean(0)) / v.std(0).clamp_min(1e-12)
            semantic = 1 - ref["emb"][t] @ ref["emb"][s].T
            profile = 1 - unit(a.sqrt())[t] @ unit(a.sqrt())[s].T
            distance = torch.cdist(v[t], v[s]).square() / v.shape[1] + semantic + profile
            return normalized((-distance).exp())
        v = torch.stack((row, col, ent), 1)
        v = (v - v.mean(0)) / v.std(0).clamp_min(1e-12)
        return normalized((-torch.cdist(v[t], v[s]).square() / 2).exp())
    priors = {
        "graph_ridge": "out",
        "uniform_ridge": "uniform",
        "semantic_ridge": "semantic",
        "profile_ridge": "profile",
    }
    if method in priors:
        prior = weights(priors[method], ref, part, topology, group)
        cov = ref["cov"]
        ridge = 0.1 * cov.diag().mean().clamp_min(1e-24)
        rhs = ref["cross_cov"][t][:, s] + ridge * prior
        return torch.linalg.solve(cov[s][:, s] + ridge * eye(len(s)), rhs.T).T
    if method in ("ridge", "lowrank", "crossridge", "crosslowrank"):
        c = ref["cov"]
        response = ref["cross_cov"] if method.startswith("cross") else c
        if method.endswith("lowrank"):
            vals, vec = torch.linalg.eigh(c)
            rank = min(8, n)
            basis = vec[:, -rank:]
            c = (basis * vals[-rank:].clamp_min(0)) @ basis.T
            response = (response @ basis) @ basis.T
        scale = 0.1 * c.diag().mean().clamp_min(1e-24)
        return torch.linalg.solve(c[s][:, s] + scale * eye(len(s)), response[t][:, s].T).T
    raise ValueError(method)


GRAPH = ("out", "in", "two", "diffusion", "harmonic", "community", "blend", "graph_ridge")
OTHER = (
    "zero",
    "uniform",
    "marginal",
    "semantic",
    "profile",
    "random",
    "ridge",
    "lowrank",
    "crossridge",
    "crosslowrank",
    "semantic_blend",
    "profile_blend",
    "nuisance",
    "uniform_ridge",
    "semantic_ridge",
    "profile_ridge",
)


def make_operators(ref, parts, nulls, permuted):
    ops = {}
    nullcomm = [communities(a, 8, "directed", 315) for a in nulls]
    for method in GRAPH + OTHER:
        ops[method] = torch.stack([weights(method, ref, p) for p in parts])
        if method not in GRAPH:
            continue
        wn = [
            torch.stack([weights(method, ref, p, a, c) for p in parts])
            for a, c in zip(nulls, nullcomm)
        ]
        ops["null_" + method] = torch.stack(wn).mean(0)
        group = communities(permuted, 8, "directed", 315)
        ops["label_" + method] = torch.stack(
            [weights(method, ref, p, permuted, group) for p in parts]
        )
    return ops


def source_prediction(source, op, source_gain, target_gain, marginal=False):
    """Only observed rows and fixed reference-derived tensors enter this boundary.

    source is family × direction × partition × observed cue × response.
    """
    standardized = source / source_gain
    if marginal:
        row = standardized.mean(-1, keepdim=True)
        column = standardized.mean(-2, keepdim=True)
        level = torch.einsum("pts,frpsk->frptk", op, row)
        return (column + level - row.mean(-2, keepdim=True)) * target_gain
    return torch.einsum("pts,frpsk->frptk", op, standardized) * target_gain


def gains(a, parts, mode):
    amp = (a + 1e-4).pow(0.25) if mode == "neutral_gain" else torch.ones_like(a)
    return amp[parts[:, 0]], amp[parts[:, 1]]


def load_cohort(model, split, lane="core"):
    allf = [f for f in read(DATA / "families.json") if f["split"] == split]
    fs = []
    rows = []
    eligible = []
    for f in allf:
        path = OUT / lane / model / f["id"]
        if not path.with_suffix(".json").exists():
            if lane == "core":
                raise FileNotFoundError(path)
            continue
        data = load_arrays(path.with_suffix(".npz"))["p"]
        meta = read(path.with_suffix(".json"))["rows"]
        fs.append(f)
        rows.append(data)
        eligible.append(all(r["natural"]["exact"] for r in meta))
    return fs, torch.stack(rows), tensor(eligible, torch.bool)


def boundary(laws, parts):
    # Keep the writer and order axes explicit. Cross directions share no target rows with their source set.
    n = parts.shape[-1] * 2
    z = laws[..., :n].clamp_min(0).sqrt().reshape(len(laws), 2, 2, n, n)
    d = z[:, :, 0] - z[:, :, 1]
    return d[:, :, parts[:, 0]], d.flip(1)[:, :, parts[:, 1]], d


def measurements(x, y):
    dot = (x * y).mean((-1, -2))
    energy = x.square().mean((-1, -2))
    target = y.square().mean((-1, -2))
    dims = (1, 2)
    per_cell = (x.sign() == y.sign()).double().mean((-1, -2))
    cos = dot / (energy * target).clamp_min(1e-50).sqrt()
    return dict(
        margin=dot.mean(dims),
        energy=energy.mean(dims),
        target=target.mean(dims),
        mse=(energy + target - 2 * dot).mean(dims),
        cosine=cos.mean(dims),
        direction=per_cell.mean(dims),
    )


def accuracy(x, eps):
    return (torch.where(x.abs() <= eps, torch.zeros_like(x), x).sign() + 1) / 2
