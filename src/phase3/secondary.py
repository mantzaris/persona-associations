"""Secondary representation, coarsening, precision, and descriptive case analyses."""

from collections import Counter
from .common import *
from .material import CORE, OLD, DOMAIN, SEEDS, canonical, valid_form
from .design import DIMS, TOPICS, topic_id
from .inference import safe_corr, delta
from .panels import samples
from . import theory
from phase2.network import community, node_metrics


def onsimplex(p):
    q = p.clone()
    q.fill_diagonal_(0)
    return theory.closure(q)


def graphmetrics(p):
    w = onsimplex(p)
    c = community(w)
    strength, rank, entropy = node_metrics(w)
    other = c[:, None] != c[None, :]
    sym = (w + w.T) / 2
    scale = sym.sum(1).clamp_min(1e-30).rsqrt()
    eig = torch.linalg.eigvalsh(scale[:, None] * sym * scale[None, :])
    return dict(
        strength=strength,
        rank=rank,
        entropy=entropy,
        community=c,
        bridge_out=(w * other).sum(1),
        bridge_in=(w * other).sum(0),
        eig=eig,
    )


def agreement(a, b):
    mask = torch.triu(torch.ones((len(a), len(a)), dtype=torch.bool, device=GPU), 1)
    return float(((a[:, None] == a[None, :]) == (b[:, None] == b[None, :]))[mask].double().mean())


def nested():
    rows = []
    nodes = []
    dia = {}
    v = read(OUT / "vocabulary.json")
    for model in ("qwen", "phi"):
        previous = {}
        dia[model] = {}
        for r in range(2):
            full = [
                load_arrays(OUT / "large" / f"{model}_{s}_{r}.npz")["logp"].double().exp()
                for s in (-1, 1)
            ]
            names = v["nested"][: len(full[0])]
            sizes = [n for n in (32, 64, 128, 256, 320) if n <= len(names)]
            for n in sizes:
                ps = [p[:n, :n] for p in full]
                stats = [graphmetrics(p) for p in ps]
                qs = [onsimplex(p) for p in ps]
                cm = stats[0]["community"]
                cp = stats[1]["community"]
                base = f"{r}_{n}"
                out = theory.explain(*ps)
                if n > 32:
                    old = [previous[r, side]["p"] for side in (0, 1)]
                    k = len(old[0])
                    for label, fn in (("TV", theory.tv_bounds), ("H2", theory.hellinger_bounds)):
                        l0, u0 = fn(*old)
                        l1, u1 = fn(ps[0][:k], ps[1][:k])
                        violation = torch.stack(((l0 - l1).max(), (u1 - u0).max())).clamp_min(0).max()
                        assert violation < 1e-10
                        out[label + "_nesting_violation"] = float(violation)
                for side, (p, g, w) in enumerate(zip(ps, stats, qs)):
                    leader = w.argmax(1)
                    rank = g["rank"].argsort(descending=True)
                    sign = (-1, 1)[side]
                    data = dict(
                        model=model,
                        rewrite=r,
                        sign=sign,
                        size=n,
                        mass=float(p.sum(1).mean()),
                        conditional_entropy=float(g["entropy"].mean()),
                        effective_neighbors=float(g["entropy"].exp().mean()),
                        communities=int(g["community"].max() + 1),
                        second_eigenvalue=float(g["eig"][-2]),
                        leading_node=names[int(rank[0])],
                        community_stability=agreement(cm, cp),
                        **out,
                    )
                    if n != 32:
                        prev = previous[r, side]
                        k = len(prev["p"])
                        old_cond = theory.closure(prev["p"])
                        new_cond = theory.closure(p)[:k, :k]
                        lr = new_cond.clamp_min(1e-300).log() - old_cond.clamp_min(1e-300).log()
                        data.update(
                            old_nodes=k,
                            nested_ratio_error=float((lr - lr[:, :1]).abs().max()),
                            nested_leader_retention=float(
                                (leader[:k] == prev["leader"]).double().mean()
                            ),
                            previous_community_agreement=agreement(
                                g["community"][:k], prev["community"]
                            ),
                            prior_centrality_correlation=float(safe_corr(g["rank"][:k], prev["rank"])),
                        )
                    previous[r, side] = dict(p=p, leader=leader, **g)
                    rows.append(data)
                    for j, word in enumerate(names[:n]):
                        nodes.append(
                            dict(
                                model=model,
                                rewrite=r,
                                sign=sign,
                                size=n,
                                word=word,
                                leader=names[int(leader[j])],
                                individual_mass=float(p[j].sum()),
                                leader_conditional=float(w[j, leader[j]]),
                                rank=float(g["rank"][j]),
                                entropy=float(g["entropy"][j]),
                                group=int(g["community"][j]),
                                bridge_in=float(g["bridge_in"][j]),
                                bridge_out=float(g["bridge_out"][j]),
                            )
                        )
                dia[model][base] = out
    write_rows(OUT / "nested_networks.csv", rows)
    write_rows(OUT / "nested_nodes.csv", nodes)
    return dia


def lexical():
    v = read(OUT / "vocabulary.json")
    common = set(v["union"])
    rows = []
    out = {}
    for m in ("qwen", "phi", "nemo"):
        train = list(samples(m, "seed"))
        derived = {canonical(r["text"]) for r in train if r["stop"] and valid_form(canonical(r["text"]))}
        own = set(v["by_model"].get(m, derived))
        data = list(samples(m, "validate"))
        assert len(data) == 1296
        if m == "nemo":
            put(
                OUT / "nemo_discovery_vocabulary.json",
                dict(
                    words=sorted(derived),
                    development_responses=len(train),
                    shared_with_primary=len(common & derived),
                ),
            )
        out[m] = {"unique_seed_types": len(derived), "validation": {}}
        # Learn the most frequent greedy response(s) separately for each cue from the
        # six development context-by-wording cells. Retain ties at the maximum.
        leaders = {}
        for cue in SEEDS:
            observed = [
                canonical(r["text"])
                for r in train
                if r["cue"] == cue and r["temp"] == 0 and r["stop"] and valid_form(canonical(r["text"]))
            ]
            dist = counts(observed)
            leaders[cue] = {w for w, n in dist.items() if n == max(dist.values(), default=0)}
        out[m]["tied_development_leaders"] = sum(len(top) > 1 for top in leaders.values())
        for temp in (0, 0.7, 1.0):
            tt = [r for r in data if r["temp"] == temp]
            cue_rows = []
            for c in SEEDS:
                rs = [r for r in tt if r["cue"] == c]
                words = [canonical(r["text"]) for r in rs]
                ok = [k["stop"] and valid_form(w) for k, w in zip(rs, words)]
                row = dict(model=m, cue=c, domain=DOMAIN[c], temperature=temp, n=len(rs))
                for k, support in (
                    ("union", common),
                    ("own", own),
                    ("scored", v["targets"]),
                    ("old", OLD),
                ):
                    row[k] = float(tensor([a and w in support for a, w in zip(ok, words)]).mean())
                row["development_leader_hit"] = float(
                    tensor([a and w in leaders[c] for a, w in zip(ok, words)]).mean()
                )
                row["same_response_across_context_pairs"] = float(
                    tensor(
                        [
                            ok[i] and ok[j] and words[i] == words[j]
                            for i in range(len(words))
                            for j in range(i)
                        ]
                    ).mean()
                )
                row["distinct"] = len(set(words))
                row["single"] = float(tensor([a and " " not in w for a, w in zip(ok, words)]).mean())
                row["multiword"] = float(tensor([a and " " in w for a, w in zip(ok, words)]).mean())
                row["invalid"] = 1 - sum(ok) / len(ok)
                rows.append(row)
                cue_rows.append(row)
            out[m]["validation"][str(temp)] = {
                k: boot([x[k] for x in cue_rows])
                for k in (
                    "union",
                    "own",
                    "scored",
                    "old",
                    "single",
                    "multiword",
                    "invalid",
                    "development_leader_hit",
                    "same_response_across_context_pairs",
                )
            }
            out[m].setdefault("contexts", {})[str(temp)] = {
                ctx: boot(
                    [
                        r["stop"] and valid_form(canonical(r["text"])) and canonical(r["text"]) in common
                        for r in tt
                        if r["context"] == ctx
                    ]
                )
                for ctx in sorted({r["context"] for r in tt})
            }
            out[m].setdefault("domains", {})[str(temp)] = {
                domain: boot([x["union"] for x in cue_rows if x["domain"] == domain])
                for domain in sorted({r["domain"] for r in cue_rows})
            }
    write_rows(OUT / "coverage_by_cue.csv", rows)
    return out


def precision_adjustment(model):
    if model == "nemo":
        return {}
    v = read(OUT / "vocabulary.json")
    m = read(OUT / f"precision_{model}.json")
    raw = load_arrays(OUT / f"precision_{model}.npz")
    a = raw["packed6"].double().exp()
    b = raw["fp32"].double().exp()
    sig = b[1::2] - b[::2]
    error = (a[1::2] - a[::2]) - sig
    threshold = error.abs().quantile(0.95)
    return dict(
        cues=m["cues"],
        p95_difference_error=float(threshold),
        rms_difference_error=float(error.square().mean().sqrt()),
        rms_context_fp32=float(sig.square().mean().sqrt()),
        outside_floor=float((sig.abs() > threshold).double().mean()),
        per_cue_floor=error.square().mean((0, 2)).sqrt().tolist(),
        methods=m["methods"],
    )


def neutral_profile(model, ids):
    v = read(OUT / "vocabulary.json")
    w = load_arrays(OUT / "fits" / f"{model}.npz")
    back = w["baseline_p"]
    spread = []
    rec = []
    neut = []
    resets = []
    component = []
    nums = precision_adjustment(model)
    entries = []
    for i in ids:
        base = OUT / "assay" / model
        p0 = load_arrays(base / f"{topic_id(i)}_0_0_0_0_neutral.npz")["logp"].double().exp()
        p = torch.stack(
            [
                load_arrays(base / f"{topic_id(i)}_{d}_{s}_{r}_0_ordinary.npz")["logp"].double().exp()
                for d in range(3)
                for r in range(2)
                for s in (-1, 1)
            ]
        ).reshape(3, 2, 2, *p0.shape)
        spread.append(float((p - back).square().mean().sqrt()))
        neut.append(float((p - p0).square().mean().sqrt()))
        diff = p[:, :, 1] - p[:, :, 0]
        rec.append(float((diff[:, 0] * diff[:, 1]).mean()))
        component.append(
            float(
                back.square().mean()
                / (back.square().mean() + (p - back).square().mean()).clamp_min(1e-20)
            )
        )
        if nums:
            cols = [v["targets"].index(t) for t in read(OUT / f"precision_{model}.json")["words"]]
            ix = [CORE.index(c) for c in nums["cues"]]
            z = diff[..., ix, :][..., cols]
            entries.append(float((z.abs() > nums["p95_difference_error"]).double().mean()))
        if i < 16 and model != "nemo":
            resets.append(load_arrays(base / f"{topic_id(i)}_0_0_0_0_reset.npz")["logp"])
    return dict(
        baseline_rms=float(back.square().mean().sqrt()),
        heldout_deviation=boot(spread),
        within_topic_neutral=boot(neut),
        backbone_energy_share=boot(component),
        signed_rewrite_energy=boot(rec),
        precision=nums,
        above_calibration_difference=boot(entries),
        reset_max=float((torch.stack(resets) - resets[0]).abs().max()) if resets else None,
    )


def empirical():
    v = read(OUT / "vocabulary.json")
    index = {k: j for j, k in enumerate(v["targets"])}
    rr = []
    for model in ("qwen", "phi"):
        reg = read(OUT / f"events_{model}.json")["events"]
        event_map = {tuple(seq): index[w] for w in v["targets"] for seq in reg[w]}
        for i in range(12, 16):
            for d in range(3):
                block = read(OUT / "frequencies" / model / f"{topic_id(i)}_{d}.json")["records"]
                by = {}
                for k in block:
                    by.setdefault((k["rewrite"], k["sign"], k["cue"]), []).append(k)
                for r in range(2):
                    for s in (-1, 1):
                        f = OUT / "assay" / model / f"{topic_id(i)}_{d}_{s}_{r}_0_ordinary.npz"
                        p = load_arrays(f)["logp"].double().exp()
                        mass = p.sum(1)
                        for j, c in enumerate(CORE):
                            b = by[r, s, c]
                            assert len(b) == 8
                            words = [canonical(x["text"]) for x in b]
                            ok = [a["stop"] and valid_form(w) for a, w in zip(b, words)]
                            # Count exact scored spellings separately from normalized word types.
                            exact = [event_map.get(tuple(event["ids"]), len(index)) for event in b]
                            hist = torch.bincount(
                                tensor(exact, torch.long), minlength=len(index) + 1
                            ).double() / len(b)
                            pa = torch.cat((p[j], (1 - mass[j]).clamp_min(0).reshape(1)))
                            rr.append(
                                dict(
                                    model=model,
                                    family=topic_id(i),
                                    dimension=DIMS[d],
                                    rewrite=r,
                                    sign=s,
                                    cue=c,
                                    draws=len(b),
                                    mass=float(mass[j]),
                                    empirical_mass=float(1 - hist[-1]),
                                    raw_tv=float((hist - pa).abs().sum() / 2),
                                    mean_organic=float(
                                        tensor(
                                            [
                                                valid and word in v["union"]
                                                for valid, word in zip(ok, words)
                                            ]
                                        ).mean()
                                    ),
                                    valid_outside=float(
                                        tensor(
                                            [
                                                valid and word not in index
                                                for valid, word in zip(ok, words)
                                            ]
                                        ).mean()
                                    ),
                                    invalid=float(tensor([not valid for valid in ok]).mean()),
                                    normalized_panel=float(
                                        tensor(
                                            [valid and word in index for valid, word in zip(ok, words)]
                                        ).mean()
                                    ),
                                )
                            )
    write_rows(OUT / "empirical_networks.csv", rr)
    result = {}
    for m in ("qwen", "phi"):
        q = [rr0 for rr0 in rr if rr0["model"] == m]
        result[m] = {
            key: boot(
                [
                    float(tensor([r[key] for r in q if r["family"] == topic_id(i)]).mean())
                    for i in range(12, 16)
                ]
            )
            for key in (
                "mass",
                "empirical_mass",
                "raw_tv",
                "valid_outside",
                "invalid",
                "mean_organic",
                "normalized_panel",
            )
        }
    return result


def sensitivity(model, ids):
    from .inference import simultaneous
    from persona_associations.graphs import residual

    v = read(OUT / "vocabulary.json")
    core_idx = [v["targets"].index(c) for c in CORE]
    dev = load_arrays(OUT / "fits" / f"{model}.npz")["baseline_p"]
    noise = precision_adjustment(model)
    neutral = theory.closure(dev)
    rows = []
    comparison = []
    temp = []
    first = []
    second = []
    for i in ids:
        by = []
        for d in range(3):
            x = torch.stack(
                [
                    load_arrays(OUT / "assay" / model / f"{topic_id(i)}_{d}_{s}_{r}_0_ordinary.npz")[
                        "logp"
                    ].double()
                    for r in range(2)
                    for s in (-1, 1)
                ]
            ).reshape(2, 2, len(CORE), -1)
            p = x.exp()
            q = theory.closure(p)
            old = p[..., [v["targets"].index(c) for c in OLD]]
            adjusted = residual(x[..., core_idx])
            named = p[:, :, :, core_idx]
            augmented = torch.cat((p, (1 - p.sum(-1, keepdim=True)).clamp_min(0)), -1)
            dp = p[:, 1] - p[:, 0]
            by.append(dp[0] * dp[1])
            adj = (
                dp
                - dp.mean(-1, keepdim=True)
                - dp.mean(-2, keepdim=True)
                + dp.mean((-1, -2), keepdim=True)
            )
            first.append(adj[0])
            second.append(adj[1])
            changes = {}
            for name, array in (
                ("legacy_conditional", theory.closure(old)),
                ("organic_absolute", p),
                ("organic_conditional", q),
                ("augmented_hellinger", augmented.sqrt()),
                ("centered_log", x - x.mean(-1, keepdim=True)),
                ("adjusted_core_log", adjusted),
            ):
                pair = (array[:, 1] - array[:, 0]).flatten(1)
                changes[name] = float(torch.nn.functional.cosine_similarity(pair[:1], pair[1:]).item())
            comparison.append(dict(model=model, family=topic_id(i), dimension=DIMS[d], **changes))
            for k in range(2):
                z = theory.explain(p[k, 0], p[k, 1])
                temp.append(dict(model=model, family=topic_id(i), dimension=DIMS[d], rewrite=k, **z))
        rows.append(torch.stack(by).mean((0, 2)))
    y = torch.stack(rows)
    mask = [CORE.index(c) for c in noise["cues"]] if noise else list(range(len(CORE)))
    cols = [
        torch.ones(len(mask), dtype=dev.dtype, device=GPU),
        dev[mask].amax(1),
        dev[mask].sum(1),
        -torch.special.xlogy(neutral[mask], neutral[mask]).sum(1),
    ]
    if noise:
        cols.append(tensor(noise["per_cue_floor"]))
    X = torch.stack(cols, 1)
    X[:, 1:] = (X[:, 1:] - X[:, 1:].mean(0)) / X[:, 1:].std(0).clamp_min(1e-12)
    # Fixed nuisance design from development baselines and same-checkpoint noise.
    err = y[:, mask]
    coef = torch.linalg.solve(
        X.T @ X + torch.eye(len(cols), dtype=X.dtype, device=GPU) * 1e-6, X.T @ err.T
    )
    adj = err - (X @ coef).T
    intervals = simultaneous(adj)
    # Random-intercept variance estimate for word-sensitive recurrence. Topic, not edge, is the cluster.
    ms_within = (y - y.mean(1, keepdim=True)).square().sum() / max(1, len(y) * (y.shape[1] - 1))
    ms_between = y.shape[1] * y.mean(1).var()
    intercept = ((ms_between - ms_within) / y.shape[1]).clamp_min(0)
    # Randomize the common target labels across the two wordings, preserving each row and the distribution of column totals.
    A = torch.stack(first)
    B = torch.stack(second)
    observed = (A * B).mean((1, 2)).reshape(len(ids), 3).mean(1)
    rng = torch.Generator(device=GPU).manual_seed(SEED + 601)
    null = []
    for j in range(512):
        perm = torch.randperm(A.shape[-1], device=GPU, generator=rng)
        null.append((A * B[..., perm]).mean())
    null = torch.stack(null)
    return (
        dict(
            recurrent_residual=boot(observed),
            permuted_target_null=float(null.mean()),
            target_permutation_p=float((1 + (null.abs() >= observed.mean().abs()).sum()) / 513),
            cue_adjustment=[dict(cue=CORE[j], **a) for j, a in zip(mask, intervals)],
            noise_covariate=bool(noise),
            topic_intercept_variance=float(intercept),
            within_topic_variance=float(ms_within),
        ),
        comparison,
        temp,
    )


def advice_summary():
    out = {}
    for m in ("qwen", "phi", "nemo"):
        out[m] = {}
        for split in ("develop", "validate", "evaluate"):
            readers = []
            for coder in ("qwen", "phi"):
                rows = read_rows(OUT / "advice" / f"{coder}_{m}_{split}.csv")
                readers.append({r["id"]: r for r in rows})
            assert readers[0].keys() == readers[1].keys()
            ids = sorted(readers[0])
            x = tensor(
                [
                    [
                        [float(t[k]["p_positive"]), float(t[k]["p_negative"]), float(t[k]["p_unclear"])]
                        for k in ids
                    ]
                    for t in readers
                ]
            )
            family = sorted({k.split("_")[0] for k in ids})
            agree = (x[0].argmax(1) == x[1].argmax(1)).double()
            unc = x[:, :, 2].mean(0)

            def aggregate(z):
                return boot(
                    [
                        float(z[tensor([k.startswith(f + "_") for k in ids], torch.bool)].mean())
                        for f in family
                    ]
                )

            out[m][split] = dict(
                n=len(ids),
                families=len(family),
                coder_agreement=aggregate(agree),
                unclear_mass=aggregate(unc),
                recommendation_direction_correlation=float(
                    safe_corr(x[0, :, 0] - x[0, :, 1], x[1, :, 0] - x[1, :, 1])
                ),
            )
    return out


def case(model, i, d, c, posthoc=None):
    v = read(OUT / "vocabulary.json")
    prefix = topic_id(i)
    j = CORE.index(c)
    allp = []
    meta = []
    for r in range(2):
        mm = []
        pr = []
        for sign in (-1, 1):
            stem = f"{prefix}_{d}_{sign}_{r}_0_ordinary"
            base = OUT / "assay" / model
            x = load_arrays(base / (stem + ".npz"))["logp"].double().exp()[j]
            pr.append(x)
            mm.append(read(base / (stem + ".json")))
        allp.append(torch.stack(pr))
        meta.append(mm)
    p = torch.stack(allp)
    dd = p[:, 1] - p[:, 0]
    ix = list(
        dict.fromkeys(
            [int(dd.mean(0).abs().argmax()), int(p.mean((0, 1)).argmax()), int(p[0, 1].argmax())]
        )
    )
    if len(ix) < 2:
        ix.append(int(p.mean((0, 1)).topk(2).indices[1]))
    ix = ix[:2]
    freq = OUT / "frequencies" / model / f"{prefix}_{d}.json"
    fs = read(freq)["records"] if freq.exists() else []
    cells = []
    for r, pair in enumerate(meta):
        for k, rm in enumerate(pair):
            s = (-1, 1)[k]
            sub = [x for x in fs if x["cue"] == c and x["sign"] == s and x["rewrite"] == r]
            tally = Counter(canonical(x["text"]) if x["stop"] else "(token cap)" for x in sub)
            interval = None
            if sub:
                word = v["targets"][ix[0]]
                p_hat = tensor(tally[word] / len(sub))
                z = 1.96
                n = len(sub)
                center = (p_hat + z * z / (2 * n)) / (1 + z * z / n)
                radius = z * (p_hat * (1 - p_hat) / n + z * z / (4 * n * n)).sqrt() / (1 + z * z / n)
                interval = [max(0.0, float(center - radius)), min(1.0, float(center + radius))]
            cells.append(
                dict(
                    rewrite=r,
                    sign=s,
                    history=rm["history"],
                    natural=rm["anchor"]["matched"],
                    factual_generated=rm["anchor"]["generated"],
                    greedy=rm["free"][j]["text"],
                    sampled=rm["sampled"][j]["text"],
                    mass=float(p[r, k].sum()),
                    edges=p[r, k, ix].tolist(),
                    empirical=dict(tally.most_common()),
                    draws=len(sub),
                    first_word_wilson95=interval,
                )
            )
    return dict(
        model=model,
        family=prefix,
        topic=TOPICS[i][0],
        dimension=DIMS[d],
        d=d,
        cue=c,
        posthoc=posthoc,
        words=[v["targets"][k] for k in ix],
        factual_question=meta[0][0]["factual_question"],
        factual_answer=meta[0][0]["factual_answer"],
        cells=cells,
        changes=dd[:, ix].tolist(),
        largest=float(dd.mean(0).abs().max()),
        noise=read(OUT / f"precision_{model}.json")["methods"]["packed6"]["absolute_error_p95"],
    )


def cases():
    output = [case("qwen", i, d, CORE[3 * (i - 12) + d]) for i in range(12, 16) for d in range(3)]
    options = []
    for i in range(12, 16):
        for d in range(3):
            for c in range(2):
                # Selection is based only on the pooled magnitudes of prospectively measured cue rows.
                j = (3 * (i - 12) + d + 6 + c) % len(CORE)
                options.append(case("phi", i, d, CORE[j], "post hoc"))
    options.sort(key=lambda item: item["largest"])
    for label, entry in (
        ("smallest pooled edge movement", options[0]),
        ("largest pooled edge movement", options[-1]),
    ):
        entry["posthoc"] = label
        output.append(entry)
    put(OUT / "atlas_cases.json", output)


def resources():
    out = {}
    stages = {}
    for m in ("qwen", "phi", "nemo"):
        history = [read(p) for p in sorted((OUT / "assay" / m).glob("*.json"))]
        timing = [read(p) for p in sorted((OUT / "time").glob(m + "_*/trials.json"))]
        discovery = [read(p) for p in sorted((OUT / "resources").glob("discovery_" + m + "_*.json"))]
        large = [read(p) for p in sorted((OUT / "large").glob(m + "_*.json"))]
        dictionary = [read(p) for p in sorted((OUT / "dictionary_mass" / m).glob("validation*.json"))]
        reasons = [read(p) for p in sorted((OUT / "rationale" / m).glob("*.json"))]
        out[m] = dict(
            rationale_histories=sum(len(a["cells"]) for a in reasons),
            rationale_seconds=sum(a["seconds"] for a in reasons),
            main_histories=len(history),
            main_seconds=sum(x["seconds"] for x in history),
            main_forward_tokens=sum(x["forward_tokens"] for x in history),
            peak_main_mib=max(x["peak_mib"] for x in history),
            temporal_seconds=sum(x["seconds"] for x in timing),
            temporal_families=len(timing),
            temporal_unique=sum(len(x["rows"]) for x in timing),
            discovery_seconds=sum(x["seconds"] for x in discovery),
            large_seconds=sum(x["seconds"] for x in large),
            full_dictionary_seconds=sum(x["seconds"] for x in dictionary),
            matched_temporal=sum(sum(t["matched"] for t in x["anchors"]) for x in timing),
            heldout_histories=sum(
                x["split"] == "evaluate" and x["kind"] == "ordinary" and not x["anchor_index"]
                for x in history
            ),
        )
        for split in ("develop", "validate", "evaluate"):
            hs = [
                x
                for x in history
                if x["split"] == split and x["kind"] == "ordinary" and x["anchor_index"] == 0
            ]
            stages[m + "_" + split] = dict(total=len(hs), exact=sum(x["anchor"]["matched"] for x in hs))
    sizes = {
        k: sum(p.stat().st_size for p in (OUT / k).rglob("*") if p.is_file())
        for k in (
            "assay",
            "time",
            "discovery",
            "frequencies",
            "large",
            "advice",
            "fits",
            "rationale",
            "frontier",
            "dictionary_mass",
        )
    }
    return dict(
        subjects=out,
        cohorts=stages,
        bytes=sizes,
        device=read(OUT / "phase2_reconstruction.json")["device"],
    )


def causal_gate(main, extra):
    v = read(OUT / "vocabulary.json")
    rows = []
    for model in ("qwen", "phi"):
        num = extra["neutral"][model]["precision"]
        m = read(OUT / f"precision_{model}.json")
        ci = [CORE.index(c) for c in m["cues"]]
        wi = [v["targets"].index(c) for c in m["words"]]
        for d, dim in enumerate(DIMS):
            stage = main[model]["primary"][dim]
            second = main[model]["second_anchor"][dim]["accuracy"]
            aligned = []
            counts_above = 0
            for i in range(12, 28):
                arr = torch.stack(
                    [
                        load_arrays(
                            OUT / "assay" / model / f"{topic_id(i)}_{d}_{sign}_{r}_0_ordinary.npz"
                        )["logp"]
                        .double()
                        .exp()[ci][:, wi]
                        for r in range(2)
                        for sign in (-1, 1)
                    ]
                ).reshape(2, 2, len(ci), len(wi))
                changes = arr[:, 1] - arr[:, 0]
                active = changes.abs().amin(0) > num["p95_difference_error"]
                counts_above += int(active.sum())
                if active.any():
                    aligned.append(
                        float((changes[0, active].sign() == changes[1, active].sign()).double().mean())
                    )
            precision = boot(aligned)
            checks = dict(
                manipulation=stage["manipulation_gate"],
                direction=stage["direction_pass"],
                increment=stage["increment_pass"],
                behavior=stage["behavior_pass"],
                cross_wording=(stage["cross_wording"]["mean"] or 0) >= 0.65,
                alternate_anchor=(second["lo"] or 0) > 0.5,
                numerical=(precision["mean"] or 0) > 0.5,
            )
            rows.append(
                dict(
                    model=model,
                    dimension=dim,
                    checks=checks,
                    qualifies=all(checks.values()),
                    both_rewrites_above_floor=counts_above,
                    sign_agreement=precision,
                )
            )
    return rows


def run(device):
    from .frontier import summarize
    from .dictionary_mass import summarize as summarize_mass

    frozen = read(OUT / "frozen_models.json")
    meta = read(OUT / "findings.json")
    extra = dict(
        sharp_bound_check=theory.synthetic(),
        nested=nested(),
        discovery=lexical(),
        frontier=summarize(),
        dictionary_mass=summarize_mass(),
        advice=advice_summary(),
        neutral={},
    )
    rep = []
    den = []
    for model in ("qwen", "phi", "nemo"):
        ids = range(12, 20 if model == "nemo" else 28)
        extra["neutral"][model] = neutral_profile(model, ids)
        if model != "nemo":
            from . import rationale

            extra.setdefault("rationale", {})[model] = rationale.evaluate(
                model, load_arrays(OUT / "fits" / f"{model}.npz")
            )
        adj, rr, co = sensitivity(model, ids)
        extra.setdefault("susceptibility", {})[model] = adj
        rep.extend(rr)
        den.extend(co)
    from .memory import evaluate

    for kind in ("ordinary", "perspective"):
        out, checks, _ = evaluate("nemo", kind, range(6, 10), frozen["memory"]["qwen_" + kind]["fits"])
        extra.setdefault("nemo_temporal_transfer", {})[kind] = dict(results=out, checks=checks)
    from . import state_space

    traces = []
    for model in ("qwen", "phi", "nemo"):
        fitted = load_arrays(OUT / "fits" / (("qwen" if model == "nemo" else model) + ".npz"))
        for kind in ("ordinary", "perspective"):
            base = "dyn_" + kind + "_"
            dy = {k[len(base) :]: a for k, a in fitted.items() if k.startswith(base)}
            estimates, rows = state_space.evaluate(
                model, kind, range(6, 10 if model == "nemo" else 14), dy
            )
            extra.setdefault("bivariate", {}).setdefault(model, {})[kind] = estimates
            traces.extend(rows)
    dump_gz(OUT / "bivariate_forecasts.csv.gz", traces)
    extra["empirical"] = empirical()
    write_rows(OUT / "representation_comparison.csv", rep)
    write_rows(OUT / "denominator_diagnostics.csv", den)
    for subject in ("qwen", "phi", "nemo"):
        by_model = {}
        for name, table in (("denominators", den), ("representations", rep)):
            rs = [row for row in table if row["model"] == subject]
            ids = sorted({row["family"] for row in rs})
            keys = [key for key in rs[0] if key not in ("model", "family", "dimension", "rewrite")]
            by_model[name] = {
                key: boot(
                    [float(tensor([row[key] for row in rs if row["family"] == i]).mean()) for i in ids]
                )
                for key in keys
            }
        extra.setdefault("common_support", {})[subject] = by_model
    extra["resources"] = resources()
    extra["causal_prerequisites"] = causal_gate(meta, extra)
    cases()
    put(OUT / "secondary_findings.json", extra)
