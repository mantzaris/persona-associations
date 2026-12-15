"""Order, lexical, coverage and internal geometry comparisons outside the four tests."""

from persona_associations.io import read_rows
from .graph import *
from .network_stats import correlation, cosine_rows, block_mean
from .inference import evaluate
from .statistics import estimate


def run_one(m):
    ref = load_arrays(OUT / "calibration" / (m + ".npz"))
    fit = read(OUT / "calibration" / (m + ".json"))
    n = len(ref["a"])
    key = fit["choices"]["graph"]
    base = fit["choices"]["baseline"]
    fs, p, ok = load_cohort(m, "evaluation")
    fd, pd, od = load_cohort(m, "development")
    txt = load_arrays(OUT / "features/text.npz")
    rs, _ = evaluate(m, fs, p, only=[key, base])
    v = rs[key]["accuracy"]
    sx, y, d = boundary(p, ref["parts"])
    _, _, dd = boundary(pd, ref["parts"])
    train = txt["recency"][[f["index"] for f in fd]][od].flatten(0, 1)
    target = dd[od].flatten(0, 1).flatten(1)
    # A frozen ridge on privileged actual text predicts an entire signed behavioral difference.
    features = txt["recency"][[f["index"] for f in fs]]
    sd = train.square().mean(0).sqrt().clamp_min(1e-5)
    train = train / sd
    coef = train.T @ torch.linalg.solve(train @ train.T + 10 * eye(len(train)), target)
    prediction = ((features / sd) @ coef).reshape_as(d)
    rem = d - prediction

    def decode_delta(delta, allow=None, target_delta=None):
        method, mode = key.split(".")
        sg, tg = gains(ref["a"], ref["parts"], mode)
        x = (
            source_prediction(delta[:, :, ref["parts"][:, 0]], ref["W_" + method], sg, tg)
            * fit["scales"][key]
        )
        measured = delta if target_delta is None else target_delta
        y = measured.flip(1)[:, :, ref["parts"][:, 1]]
        if allow is None:
            return accuracy(measurements(x, y)["margin"], fit["floors"][key])
        # Refit the fixed transport rule on the allowed sources in each partition. This
        # preserves the scale of harmonic and signed regression coefficients alike.
        amp = (ref["a"] + 1e-4).pow(0.25) if mode == "neutral_gain" else torch.ones_like(ref["a"])
        family_scores = []
        for f, allowed in enumerate(allow):
            total = delta.new_zeros(())
            count = 0
            for source, target in ref["parts"]:
                src = source[allowed[source]]
                tar = target[allowed[target]]
                count += 2 * len(tar) * n
                if not len(src) or not len(tar):
                    continue
                op = weights(method, ref, (src, tar))
                forecast = (op @ (delta[f][:, src] / amp[src])) * amp[tar] * fit["scales"][key]
                total += (forecast * measured[f].flip(0)[:, tar]).sum()
            family_scores.append(total / max(1, count))
        return accuracy(torch.stack(family_scores), fit["floors"][key])

    lit = txt["literal"][[f["index"] for f in fs]]
    sim = txt["similarity"][[f["index"] for f in fs]]
    limited = ~lit & (sim <= sim.median(1, keepdim=True).values)
    rec = dict(
        zero_mse=estimate(d[ok].square().mean((1, 2, 3))),
        text_mse=estimate(rem[ok].square().mean((1, 2, 3))),
        residual_recovery=estimate(decode_delta(rem)[ok]),
        text_only_recovery=estimate(decode_delta(prediction, target_delta=d)[ok]),
        distant_nonliteral_recovery=estimate(decode_delta(d, limited)[ok]),
        distant_remaining=estimate(limited[ok].sum(1).double()),
    )
    # Descriptive associations for the prospective text-fidelity screens that passed their validation.
    screens = {}
    for judge in ("qwen", "phi"):
        diag = read(OUT / "features" / ("screen_" + judge + ".json"))["diagnostics"]
        ratings = {
            row["key"]: int(row["yes"]) for row in read_rows(DATA / ("screen_" + judge + ".csv"))
        }
        fscores = tensor(
            [[ratings[f"{f['id']}/fidelity/{r}/{j}"] for r in (0, 1) for j in range(6)] for f in fs]
        ).mean(1)
        high = ok & (fscores >= 0.75)
        screens[judge] = dict(
            controls=diag,
            mean_fidelity=estimate(fscores[ok]),
            high=estimate(v[high]),
            role="qualified" if diag["fidelity"]["qualified"] else "diagnostic only",
        )
        judged = torch.zeros_like(lit)
        related = torch.zeros_like(lit)
        for i, f in enumerate(fs):
            for j in range(n):
                ident = f"{f['id']}/relation/{j}"
                if ident in ratings:
                    judged[i, j] = True
                    related[i, j] = ratings[ident] == 1
        # Four preassigned probes per family are screened. Unrated probes have no labels.
        if diag["relation"]["qualified"]:
            keep = ~related
            screens[judge]["qualified_relation"] = dict(
                mean_judged_related=estimate(related[ok].sum(1).double()),
                exclude_judged_related=estimate(decode_delta(d, keep)[ok]),
                n_judged_per_family=int(judged[0].sum()),
            )
    fw, pw, ow = load_cohort(m, "evaluation", "within")
    rw, _ = evaluate(m, fw, pw, only=[key, base])
    by_family = {f["id"]: i for i, f in enumerate(fs)}
    assigned = tensor([by_family[f["id"]] for f in fw], torch.long)
    common = ow & ok[assigned]
    blocked = v[assigned][common]
    interleaved = rw[key]["accuracy"][common]

    def order_tv(laws):
        # Total variation of the 80-word rectangle plus one explicit complement, averaged over cues and wordings.
        named = laws.reshape(len(laws), 2, 2, n, -1)
        delta = named[:, :, 0] - named[:, :, 1]
        return ((delta.abs().sum(-1) + delta.sum(-1).abs()) / 2).mean((1, 2))

    blocked_tv = order_tv(p[assigned])[common]
    within_tv = order_tv(pw)[common]
    within = dict(
        n=len(fw),
        eligible=int(ow.sum()),
        graph=estimate(rw[key]["accuracy"][ow]),
        baseline=estimate(rw[base]["accuracy"][ow]),
        matched=dict(
            family_ids=[f["id"] for f, take in zip(fw, common.tolist()) if take],
            blocked_accuracy=estimate(blocked),
            within_accuracy=estimate(interleaved),
            blocked_minus_within_accuracy=estimate(blocked - interleaved),
            blocked_tv=estimate(blocked_tv),
            within_tv=estimate(within_tv),
            blocked_minus_within_tv=estimate(blocked_tv - within_tv),
        ),
    )

    # Each half estimates its own nuisance subspace. A source mean must never include target cues.
    def split_effect(x, kind):
        col = x.mean(-2, keepdim=True)
        row = x.mean(-1, keepdim=True)
        if kind == "response_only":
            return col.expand_as(x)
        if kind == "source_only":
            return row.expand_as(x)
        return x - col - row + x.mean((-2, -1), keepdim=True)

    name, mode = key.split(".")
    sg, tg = gains(ref["a"], ref["parts"], mode)
    nuisance = {}
    for kind in ("response_only", "source_only", "remove_both"):
        x = split_effect(sx, kind)
        targets = split_effect(y, kind)
        pred = source_prediction(x, ref["W_" + name], sg, tg) * fit["scales"][key]
        nuisance[kind] = estimate(
            accuracy(measurements(pred, targets)["margin"], fit["floors"][key])[ok]
        )
    return dict(text=rec, material=screens, within=within, marginals=nuisance)


def hidden(m):
    ref = load_arrays(OUT / "calibration" / (m + ".npz"))
    n = len(ref["a"])
    fs = read(DATA / "families.json")
    neutral = (
        torch.stack(
            [load_arrays(OUT / "reference" / m / f"neutral_{i}.npz")["cue"] for i in range(4)]
        )
        .double()
        .mean(0)
    )
    train = []
    test = []
    for f in fs:
        if f["index"] >= 4 and not 32 <= f["index"] < 48:
            continue
        path = OUT / "core" / m / f["id"]
        rows = read(path.with_suffix(".json"))["rows"]
        if not all(row["natural"]["exact"] for row in rows):
            continue
        a = load_arrays(path.with_suffix(".npz"))
        (train if f["index"] < 4 else test).append(a)

    def collect(group, k):
        return torch.stack([a[k] for a in group]).double()

    hp = collect(test, "cue")
    p = collect(test, "p")[..., :n]
    hd = collect(train, "cue")
    pd = collect(train, "p")[..., :n]
    nlay = hp.shape[2]
    out = []
    tri = torch.triu_indices(n, n, 1, device=GPU)
    i, j = tri

    def grams(h):
        centered = h - h.mean(-2, keepdim=True)
        u = unit(centered)
        return (u @ u.transpose(-2, -1))[..., i, j]

    def center_rows(z):
        return z - z.mean(-2, keepdim=True)

    mask = ~torch.eye(n, device=GPU, dtype=torch.bool)
    reference_networks = []
    b = grams(p.sqrt())
    b0 = grams(ref["a"].sqrt())
    for l in range(nlay):
        g = grams(hp[:, :, l])
        g0 = grams(neutral[l])
        h = hp[:, :, l].reshape(len(test), 2, 2, n, -1)
        x = h[:, :, 0] - h[:, :, 1]
        htrain = hd[:, :, l].reshape(len(train), 2, 2, n, -1)
        dx = htrain[:, :, 0] - htrain[:, :, 1]
        dp = pd.sqrt().reshape(len(train), 2, 2, n, n)
        y = (dp[:, :, 0] - dp[:, :, 1]).reshape(-1, n)
        design = dx.reshape(-1, dx.shape[-1])
        co = torch.linalg.solve(
            design.T @ design
            + eye(design.shape[-1])
            * max(float(design.square().sum() / design.shape[-1]) * 0.05, 1e-9),
            design.T @ y,
        )
        true = p.sqrt().reshape(len(test), 2, 2, n, n)
        t = true[:, :, 0] - true[:, :, 1]
        predicted = x @ co
        diff = g.reshape(len(test), 2, 2, -1)
        diff = diff[:, :, 0] - diff[:, :, 1]
        bd = b.reshape(len(test), 2, 2, -1)
        bd = bd[:, :, 0] - bd[:, :, 1]
        perm = torch.randperm(n, device=GPU, generator=generator(77))
        wrong = grams(hp[:, :, l, :, :][:, :, perm])
        hg = unit(center_rows(hp[:, :, l]))
        state_net = hg @ hg.transpose(-2, -1)
        neutral_u = unit(center_rows(neutral[l]))
        reference_networks.append(neutral_u @ neutral_u.T)
        # State cosine is symmetric. Both directions of the actual association square are scored.
        directed_r = correlation(state_net[..., mask], p[..., mask]).mean(1)
        state_neighbors = state_net.masked_fill(~mask, float("-inf")).topk(5, dim=-1).indices
        p_neighbors = p.masked_fill(~mask, float("-inf")).topk(5, dim=-1).indices
        shared_count = (
            (state_neighbors[..., None] == p_neighbors.unsqueeze(-2)).any(-1).sum(-1).double()
        )
        neighbor_jaccard = (shared_count / (10 - shared_count)).mean((1, 2))
        ng = state_net.mean((0, 1))
        ng.fill_diagonal_(0)
        from .graph import communities, adjusted_rand

        hc = communities((ng + 1) / 2, 8, "symmetric", 315)
        out.append(
            dict(
                layer_index=l,
                directed_association_alignment=estimate(directed_r),
                outgoing_neighbor_jaccard=estimate(neighbor_jaccard),
                baseline_alignment=estimate(correlation(g, b).mean(1)),
                permutation_control=estimate(correlation(wrong, b).mean(1)),
                beyond_neutral=estimate(correlation(g - g0, b - b0).mean(1)),
                perturbation_alignment=estimate(correlation(diff, bd).mean(1)),
                behavioral_zero_mse=estimate(t.square().mean((1, 2, 3))),
                behavioral_predicted_mse=estimate((predicted - t).square().mean((1, 2, 3))),
                community_ari=float(adjusted_rand(hc, ref["comm"])),
            )
        )
    checkpoint(
        OUT / "tables" / (m + "_representation.npz"),
        neutral_state_cosine=torch.stack(reference_networks),
        neutral_directed_probability=ref["a"],
        upper_cue_pairs=tri,
    )
    states = {}
    for field in ("anchor", "shared"):
        v = collect(test, field)
        for l in range(nlay):
            z = v[:, :, l].reshape(len(v), 2, 2, -1, v.shape[-1])
            dis = (z[:, :, 0] - z[:, :, 1]).norm(dim=-1).mean(1)
            states.setdefault(field, []).append([estimate(c) for c in dis.T])
    return dict(
        development=len(train),
        evaluation=len(test),
        projection_dimension=32,
        layers=out,
        identical_positions=states,
    )


def run(args, device):
    result = {m: dict(controls=run_one(m), representations=hidden(m)) for m in CFG["models"]}
    put(OUT / "controls.json", result)
