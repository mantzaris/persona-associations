"""Independent semantic, held-reference role and human association comparisons on the Ada."""

import csv
import zipfile
from .common import *
from .material import WORDNET_SHA
from .populations import fit_given, metrics, hard, canonical
from .observer import stratified
from .structure import weighted_corr

TOPICS = (
    "food and cooking",
    "music and sound",
    "water and motion",
    "cognition and ties",
    "household interior",
    "growth and plants",
    "time and sky",
    "measurement",
)


def ranks(x):
    # Midranks, including identical observed zero counts in free-association data.
    v, inv, c = torch.unique(x, return_inverse=True, return_counts=True, sorted=True)
    return (c.cumsum(0) - (c + 1) / 2.0)[inv].double()


def corr(x, y):
    x = x - x.mean(-1, keepdim=True)
    y = y - y.mean(-1, keepdim=True)
    return (x * y).sum(-1) / (x.norm(dim=-1) * y.norm(dim=-1)).clamp_min(1e-30)


def ami(x, y):
    x = torch.unique(x, return_inverse=True)[1]
    y = torch.unique(y, return_inverse=True)[1]
    n = len(x)
    rows = int(x.max()) + 1
    cols = int(y.max()) + 1
    t = torch.bincount(x * cols + y, minlength=rows * cols).reshape(rows, cols).double()
    a = t.sum(1, keepdim=True)
    b = t.sum(0, keepdim=True)
    mi = torch.special.xlogy(t / n, (n * t) / (a * b).clamp_min(1)).sum()
    ha = -phi(a / n).sum()
    hb = -phi(b / n).sum()
    # E[MI] under permutation conditional on both sets of group sizes.
    k = torch.arange(1, n + 1, device=GPU, dtype=torch.double)[None, None, :]
    a = a[:, :, None]
    b = b[:, :, None]

    def choose(nv, j):
        return (
            torch.lgamma(nv + 1)
            - torch.lgamma(j + 1)
            - torch.lgamma((nv - j).clamp_min(0) + 1)
        )

    valid = (k <= a) & (k <= b) & (b - k >= 0) & (n - a >= b - k)
    lp = choose(a, k) + choose(n - a, (b - k).clamp_min(0)) - choose(tensor(n), b)
    pm = lp.masked_fill(~valid, -torch.inf).exp()
    expected = (pm * k / n * (n * k / (a * b)).log()).sum()
    den = (ha + hb) / 2 - expected
    return float((mi - expected) / den) if den > 1e-15 else 1.0


def wordnet():
    loc = ROOT / ".local/phase5/wordnet.zip"
    assert file_hash(loc) == WORDNET_SHA
    with zipfile.ZipFile(loc) as z:
        ids = {}
        for line in z.read("wordnet/index.noun").decode("ascii").splitlines():
            if not line or line[0].isspace():
                continue
            t = line.split()
            ids[t[0]] = t[-int(t[2])]
        wanted = {ids[w] for w in WORDS if w in ids}
        attr = {}
        for line in z.read("wordnet/data.noun").decode("ascii").splitlines():
            if not line or not line[0].isdigit():
                continue
            t = line.split(" | ")[0].split()
            if t[0] not in wanted:
                continue
            j = 4 + 2 * int(t[3], 16)
            pn = int(t[j])
            j += 1
            hyp = [t[j + 4 * i + 1] for i in range(pn) if t[j + 4 * i] in ("@", "@i")]
            attr[t[0]] = (t[1], hyp)
    cats = [attr[ids[w]][0] if w in ids else "missing" for w in WORDS]
    rel = tensor(
        [
            [
                float(
                    i != j
                    and words1 in ids
                    and words2 in ids
                    and (
                        ids[words1] in attr[ids[words2]][1]
                        or ids[words2] in attr[ids[words1]][1]
                        or bool(set(attr[ids[words1]][1]) & set(attr[ids[words2]][1]))
                    )
                )
                for j, words2 in enumerate(WORDS)
            ]
            for i, words1 in enumerate(WORDS)
        ]
    )
    labels = {name: i for i, name in enumerate(sorted(set(cats)))}
    return (
        tensor([labels[c] for c in cats], torch.long),
        tensor([c != "missing" for c in cats], torch.bool),
        rel,
        cats,
    )


def sources():
    d = CACHE / "human"
    meta = read(DATA / "external_sources.json")
    for name, r in meta.items():
        assert file_hash(d / name) == r["sha256"]
    data = read(d / "eat.json")
    idx = {w.upper(): j for j, w in enumerate(WORDS)}
    counts = []
    tot = []
    for w in WORDS:
        items = data.get(w.upper(), [])
        row = torch.zeros(64, device=GPU, dtype=torch.double)
        names = []
        vals = []
        allcounts = []
        for item in items:
            for key, val in item.items():
                v = int(val)
                allcounts.append(v)
                if key.upper() in idx:
                    names.append(idx[key.upper()])
                    vals.append(v)
        if names:
            row.scatter_add_(0, tensor(names, torch.long), tensor(vals))
        counts.append(row)
        tot.append(float(tensor(allcounts).sum()))

    def aligned(filename, col, field):
        with (d / filename).open() as h:
            rows = list(csv.DictReader(h))
        r = {
            x[col]: float(x[field])
            for x in rows
            if x[col] in WORDS and x[field] not in ("NA", "")
        }
        return tensor([r.get(w, 0.0) for w in WORDS]), tensor(
            [w in r for w in WORDS], torch.bool
        )

    return (
        torch.stack(counts),
        tensor(tot),
        [
            aligned(*a)
            for a in (
                ("swow_cues.csv", "cue", "H"),
                ("swow_responses.csv", "response", "Freq.R1"),
                ("swow_responses.csv", "response", "Types.R1"),
            )
        ],
    )


def permutations(labels, n, seed):
    gen = rng(seed)
    t = torch.arange(len(labels), device=GPU)
    perm = t.repeat(n, 1)
    for val in labels.unique():
        ix = t[labels == val]
        perm[:, ix] = ix[torch.rand(n, len(ix), device=GPU, generator=gen).argsort(-1)]
    return perm


def node_compare(x, y, mask, sem):
    xx = ranks(x[mask])
    yy = ranks(y[mask])
    rho = corr(xx, yy)
    out = {}
    for name, g in (
        ("unrestricted", torch.zeros_like(sem)),
        ("within_instrument_group", sem),
    ):
        perm = permutations(g[mask], 4095, 504)
        rr = corr(xx[perm], yy)
        out[name] = dict(
            p_two_sided=float(
                (1 + ((rr - rr.mean()).abs() >= (rho - rr.mean()).abs() - 1e-12).sum())
                / 4096
            ),
            null_mean=float(rr.mean()),
        )
    # Fixed scores and resampled cue ranks give a descriptive finite-vocabulary interval.
    ix = torch.randint(len(xx), (4096, len(xx)), device=GPU, generator=rng(815))
    return dict(
        n=int(mask.sum()),
        rho=float(rho),
        rank_boot_ci=corr(xx[ix], yy[ix]).quantile(tensor([0.025, 0.975])).tolist(),
        permutations=out,
    )


def qap(a, h, mask, g, seed):
    # Human missing cue rows are excluded. All measured zeros remain in the comparison.
    cells = mask[:, None].expand_as(a) & ~torch.eye(64, device=GPU, dtype=torch.bool)
    y = ranks(h[cells])
    # Pre-rank both complete supports by the actual included model nodes for each permutation.
    per = permutations(g, 1535, seed)
    scores = []
    by = tensor([0], torch.long)

    def batch_ranks(z):
        val, ix = z.sort(dim=-1, stable=True)
        n = z.shape[-1]
        base = torch.arange(n, device=GPU).expand_as(ix)
        start = torch.cat(
            (
                torch.ones(len(z), 1, device=GPU, dtype=torch.bool),
                val[:, 1:] != val[:, :-1],
            ),
            1,
        )
        end = torch.cat((start[:, 1:], torch.ones_like(start[:, :1])), 1)
        l = base.masked_fill(~start, 0).cummax(1).values
        r = base.masked_fill(~end, n).flip(1).cummin(1).values.flip(1)
        return torch.zeros_like(z).scatter(1, ix, (l + r).double() / 2)

    for group in per.split(32):
        vals = a[group[:, :, None], group[:, None, :]][:, cells]
        scores.append(corr(batch_ranks(vals), y))
    rr = torch.cat(scores)
    obs = corr(ranks(a[cells]), y)
    return dict(
        observed=float(obs),
        null_mean=float(rr.mean()),
        draws=len(rr),
        n_edges=int(cells.sum()),
        p_two_sided=float(
            (1 + ((rr - rr.mean()).abs() >= (obs - rr.mean()).abs() - 1e-12).sum())
            / (len(rr) + 1)
        ),
        null_ci=rr.quantile(tensor([0.025, 0.975])).tolist(),
    )


def enrich(groups, sem):
    # Finite vocabulary hypergeometric overrepresentation; BH per partition over all group × domain cells.
    n = len(sem)
    gs = groups.max().item() + 1
    counts = onehot(groups, gs).T @ onehot(sem, 8)
    a = counts.sum(1)[:, None, None]
    b = counts.sum(0)[None, :, None]
    j = torch.arange(n + 1, device=GPU, dtype=torch.double)[None, None, :]

    def comb(x, k):
        return (
            torch.lgamma(x + 1)
            - torch.lgamma(k.clamp_min(0) + 1)
            - torch.lgamma((x - k).clamp_min(0) + 1)
        )

    valid = (j <= a) & (j <= b) & (b - j <= n - a) & (j >= counts[:, :, None])
    p = (
        (comb(a, j) + comb(n - a, b - j) - comb(tensor(n), b))
        .masked_fill(~valid, -torch.inf)
        .exp()
        .sum(-1)
        .clamp_max(1)
    )
    sp, ix = p.flatten().sort()
    adj = (
        (sp * len(sp) / torch.arange(1, len(sp) + 1, device=GPU))
        .flip(0)
        .cummin(0)
        .values.flip(0)
        .clamp_max(1)
    )
    adjusted = torch.zeros_like(adj).scatter(0, ix, adj).reshape_as(p)
    return counts, adjusted


def detail(m, wn, hum):
    ref = load_arrays(V6 / "calibration" / (m + ".npz"))
    pop = load_arrays(OUT / "population" / (m + ".npz"))
    a = ref["a"]
    hold = prob(ref["neutrals"][3])
    q = prob(ref["neutrals"][:3].mean(0))
    _, p, ok, sp = old(m)
    laws = prob(p[sp["test"] & ok, :, :, :64])
    sem = torch.arange(64, device=GPU) // 8
    emb = unit(ref["emb"])
    wc, wok, rel, wnames = wn
    human, den, swow = hum
    results = []
    details = {}
    losses = []
    groupkg = {}
    for form, k in (
        ("co_dc", 8),
        ("co_dc", 16),
        ("mixed", 16),
        ("tied_dc", 16),
        ("nested", 16),
    ):
        name = f"{form}_{k}"
        u, v = [pop[name + "_" + t] for t in ("u", "v")]
        groupkg[name] = {}
        for side, z in (("source", u), ("destination", v)):
            labels = z.argmax(1)
            groups = onehot(labels, k)
            eye = torch.eye(64, device=GPU, dtype=torch.bool)
            profile = unit(hold.sqrt()) if side == "source" else unit(hold.T.sqrt())
            positive = (groups @ groups.T).bool() & ~eye
            negative = (~positive) & ~eye
            info = {}
            for j, category in (
                ("thematic", sem),
                ("embedding", cluster(emb, k, 803)),
                ("wordnet", wc),
                ("phase6", ref["comm"]),
            ):
                mask = wok if j == "wordnet" else torch.ones_like(wok)
                info[j] = dict(
                    ari=float(adjusted_rand(labels[mask], category[mask])),
                    ami=ami(labels[mask], category[mask]),
                )
            similarities = {
                "semantic_cosine": emb @ emb.T,
                "independent_role_cosine": profile @ profile.T,
                "two_way_tie": (hold + hold.T) / 2,
                "wordnet_relation": rel,
            }
            for j, mat in similarities.items():
                info[j] = dict(
                    within=float(mat[positive].mean()),
                    between=float(mat[negative].mean()),
                )
            counts, bh = enrich(labels, sem)
            members = []
            for g in range(k):
                use = (labels == g).nonzero().flatten()
                if not len(use):
                    continue
                which = int(counts[g].argmax())
                connectivity = profile[use] @ profile[use].mean(0)
                order = use[connectivity.argsort(descending=True)]
                counterpart = (
                    hold[use].mean(0) if side == "source" else hold[:, use].sum(1)
                )
                neighbors = counterpart.topk(3).indices.tolist()
                members.append(
                    dict(
                        group=g,
                        words=[WORDS[i] for i in order.tolist()],
                        strongest_topic=TOPICS[which],
                        typical_counterparts=[WORDS[i] for i in neighbors],
                        topic_members=int(counts[g, which]),
                        topic_q=float(bh[g, which]),
                        counts_by_theme=counts[g].long().tolist(),
                        bh_q_by_theme=bh[g].tolist(),
                    )
                )
            groupkg[name][side] = dict(
                labels=labels.tolist(),
                membership_entropy=float((-phi(z).sum(1)).mean()),
                members=members,
                comparisons=info,
            )
        groupkg[name]["role_agreement"] = dict(
            ari=float(adjusted_rand(u.argmax(1), v.argmax(1))),
            ami=ami(u.argmax(1), v.argmax(1)),
        )
    cu, cv = [pop["co_dc_8_" + s] for s in ("u", "v")]
    for name in (
        "learned",
        "semantic",
        "embedding",
        "random",
        "strength_random",
        "raked_roles",
    ):
        il = []
        for j in range(
            24 if name in ("random", "strength_random", "raked_roles") else 1
        ):
            if name == "learned":
                u, v = cu, cv
            elif name in ("random", "strength_random"):
                u, v = (
                    stratified(cu, a.sum(1), 601 + j * 31, name == "strength_random"),
                    stratified(cv, a.sum(0), 701 + j * 31, name == "strength_random"),
                )
            elif name == "raked_roles":
                nn, ix, inv = canonical(prob(ref["nulls"][j]), WORDS)
                uu, vv, *_ = hard(nn, 8, 501)
                u, v = uu[inv], vv[inv]
            else:
                u = v = onehot(sem if name == "semantic" else cluster(emb, 8, 803), 8)
            b, e = fit_given(q, u, v)
            pred = u @ b @ e
            il.append(tensor([*metrics(hold, pred), *metrics(laws, pred)]))
        vals = torch.stack(il)
        losses.append(
            dict(
                method=name,
                draws=len(vals),
                neutral_kl=float(vals[:, 0].mean()),
                neutral_h2=float(vals[:, 1].mean()),
                archival_test_kl=float(vals[:, 2].mean()),
                archival_test_h2=float(vals[:, 3].mean()),
                draw_range_h2=[float(vals[:, 3].min()), float(vals[:, 3].max())],
            )
        )
    iq = torch.randperm(64, device=GPU, generator=rng(544))
    qs, ix, undo = canonical(q, WORDS)
    qq, ix2, undo2 = canonical(q[iq][:, iq], [WORDS[j] for j in iq.tolist()])
    assert torch.equal(qs, qq)
    uu = hard(qs, 8, 501)
    vv = hard(qq, 8, 501)
    diff = float(
        (
            uu[0][undo] @ uu[2] @ uu[3][:, undo]
            - (vv[0][undo2] @ vv[2] @ vv[3][:, undo2])[iq.argsort()][:, iq.argsort()]
        )
        .abs()
        .max()
    )
    assert diff < 1e-12
    hp = human / den[:, None].clamp_min(1)
    hres = dict(
        eat_cues=int((den > 0).sum()),
        target_vocabulary=len(WORDS),
        positive_named_arcs=int((human > 0).sum()),
        eat_human_named_capture=float(hp.sum(1)[den > 0].mean()),
        qap_unrestricted=qap(a, hp, den > 0, sem * 0, 614),
        qap_within_group=qap(a, hp, den > 0, sem, 615),
        swow={},
    )
    entropy = -phi(prob(a)).sum(1)
    for (tag, x), (y, mask) in zip(
        (
            ("cue_entropy", entropy),
            ("incoming_frequency", a.sum(0)),
            ("incoming_types", a.sum(0)),
        ),
        swow,
    ):
        hres["swow"][tag] = node_compare(x, y, mask, sem)
    # Human response profiles test network-role homophily on measured, supported cue nodes.
    for name, g, vec, mask in (
        ("source", cu.argmax(1), unit(hp.sqrt()), hp.sum(1) > 0),
        ("destination", cv.argmax(1), unit(hp.T.sqrt()), hp.sum(0) > 0),
    ):
        same = g[:, None] == g[None, :]
        use = (
            mask[:, None] & mask[None, :] & ~torch.eye(64, device=GPU, dtype=torch.bool)
        )
        pair = vec @ vec.T
        hres["eat_" + name + "_profile"] = dict(
            overlap=int(mask.sum()),
            within=float(pair[use & same].mean()),
            between=float(pair[use & ~same].mean()),
        )
    return dict(
        groups=groupkg, heldout=losses, human=hres, permuted_reconstruction_max=diff
    )


def run(args, device):
    wn = wordnet()
    h = sources()
    models = {m: detail(m, wn, h) for m in MODELS}
    rows = [dict(model=m, **r) for m, v in models.items() for r in v["heldout"]]
    rows_csv("semantic_controls.csv", rows)
    put(
        OUT / "semantics.json",
        dict(
            device=device,
            models=models,
            words=WORDS,
            wordnet_first_noun=wn[3],
            instrument_themes=TOPICS,
            interpretation="The 64 purposefully grouped words are a fixed vocabulary. Label permutations and node bootstrap intervals describe this instrument. SWOW results are aggregate comparisons; EAT missing cues are excluded.",
        ),
    )
