"""Independent arithmetic paths, unrestricted response draws and genuinely measured larger graphs."""

import time
from .common import *
from .engine import Reader
from .design import bound_ids, assignment, PRIMARY, chat_prefix
from .acquisition import gate
from phase3.material import messages, canonical
from phase3.precision import direct
from phase3.generation import sample
from .theory import measures


def condition(sub, f, r, arm, lag, ai, pr, cues):
    h, row, complete, canon, offset = bound_ids(sub, f, r, arm, lag, ai, pr, "standard")
    hist = h + messages([CFG["anchors"][ai]])
    return (
        hist,
        complete,
        len(row) + len(canon) - 2,
        [CFG["prompts"][pr].format(c) for c in cues],
        row,
        canon,
    )


def precision(model, dtype, device):
    dest = OUT / "precision" / f"{model}_{dtype}"
    if dest.with_suffix(".json").exists() and dest.with_suffix(".npz").exists():
        return
    sub = Reader(model, dtype)
    panel = read(OUT / "panel.json")
    cues = CFG["core"]
    words = [panel["words"][c] for c in cues]
    rows = []
    values = {}
    directmeta = []
    directvals = []
    t0 = time.monotonic()
    for i, f in enumerate(families("development", model)[:2]):
        ai, pr = assignment(f)
        for r in (0, 1):
            for a, arm in enumerate(PRIMARY):
                h, complete, apos, qs, _, _ = condition(sub, f, r, arm, 8, ai, pr, cues)
                baseline = sub.measure(h, complete, apos, qs, words)
                other = sub.measure(h, complete, apos, qs, words, cached=False, group=1)
                for k, v in (("packed", baseline), ("individual", other)):
                    for name in ("p", "bins", "probe", "answer"):
                        values.setdefault(k + "_" + name, []).append(v[name])
                if i == r == a == 0:
                    repeat = sub.measure(h, complete, apos, qs, words)
                    for name in ("p", "bins", "probe", "answer"):
                        values["repeat_" + name] = [repeat[name]]
                if i == r == 0:
                    for j in (1, 2):
                        rr = sub.prompt(h, qs[j])
                        res = direct(sub, [rr], words[j][:2], batch=4).double().exp()[0]
                        directmeta.append(
                            dict(
                                row=len(rows),
                                cue=j,
                                words=words[j][:2],
                                path="independent ordinary native sequential teacher forcing",
                            )
                        )
                        directvals.append(res)
                rows.append(dict(family=f["id"], r=r, arm=arm))
        print(model, dtype, "numerical comparison", f["id"], flush=True)
    checkpoint(
        dest.with_suffix(".npz"),
        direct=torch.stack(directvals),
        **{k: torch.stack(v) for k, v in values.items()},
    )
    put(
        dest.with_suffix(".json"),
        dict(
            model=model,
            precision=dtype,
            rows=rows,
            direct=directmeta,
            device=device,
            seconds=time.monotonic() - t0,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


def sampling(model, device):
    gate("evaluation")
    sub = Reader(model, "bf16" if model == "nemo" else "fp32")
    panel = read(OUT / "panel.json")
    cues = CFG["core"]
    for i, f in enumerate(families("evaluation", model)[:8]):
        dest = OUT / "sampling" / model / (f["id"] + ".json")
        if dest.exists():
            continue
        ai, pr = assignment(f)
        records = []
        for r in (0, 1):
            for arm in ("AB", "BA"):
                h, _, _, qs, _, _ = condition(sub, f, r, arm, 8, ai, pr, cues)
                prompts = [sub.prompt(h, q) for q in qs]
                # Eight independently seeded draws per cue. Batch by the six cue prompts.
                for n in range(8):
                    s = seed(f"draw {model} {f['id']} {r} {arm} {n}")
                    draws = sample(sub, prompts, 1.0, s, limit=9)
                    for c, row in zip(cues, draws, strict=True):
                        records.append(dict(r=r, arm=arm, cue=c, draw=n, **row))
        put(dest, dict(family=f["id"], model=model, temperature=1, records=records))
        print(model, "unrestricted", f["id"], len(records), flush=True)


def wide(args, device):
    model, mode = args[:2]
    gate("evaluation")
    sub = Reader(model, "bf16" if model == "nemo" else "fp32")
    v = read(PRIOR / "vocabulary.json")
    panel = read(OUT / "panel.json")
    subjects = families("evaluation", model)
    if mode == "square":
        nodes = list(
            dict.fromkeys(
                CFG["extended"] + [w for c in CFG["extended"] for w in panel["words"][c]] + v["nested"]
            )
        )
        nodes = nodes[: 32 if model == "nemo" else 64]
        for lag in (0, 8, 32) if model == "qwen" else (8,):
            ns = nodes[:32] if lag != 8 else nodes
            for r in (0, 1) if lag == 8 else (0,):
                for arm in ("AB", "BA"):
                    f = subjects[0]
                    ai, pr = assignment(f)
                    dst = OUT / "squares" / model / f"{f['id']}_{lag}_{r}_{arm}"
                    if dst.with_suffix(".json").exists() and dst.with_suffix(".npz").exists():
                        continue
                    h, complete, apos, qs, row, canon = condition(sub, f, r, arm, lag, ai, pr, ns)
                    answer = sub.natural(row, canon)
                    t = time.monotonic()
                    # A full coherent trie per source gives one probability law for the square row.
                    scores = sub.measure(h, complete, apos, qs, [ns] * len(ns), group=1)
                    checkpoint(dst.with_suffix(".npz"), p=scores["p"], bins=scores["bins"])
                    put(
                        dst.with_suffix(".json"),
                        dict(
                            family=f["id"],
                            lag=lag,
                            r=r,
                            arm=arm,
                            model=model,
                            nodes=ns,
                            factual=answer,
                            seconds=time.monotonic() - t,
                            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                        ),
                    )
                    print(model, "square", lag, r, arm, len(ns), flush=True)
    elif mode == "coverage":
        terms = v["union"]
        for f in subjects[:2]:
            ai, pr = assignment(f)
            for arm in ("AB", "BA"):
                dst = OUT / "coverage" / model / f"{f['id']}_{arm}"
                if dst.with_suffix(".json").exists() and dst.with_suffix(".npz").exists():
                    continue
                cues = CFG["extended"]
                h, complete, apos, qs, row, canon = condition(sub, f, 0, arm, 8, ai, pr, cues)
                answer = sub.natural(row, canon)
                words = []
                curves = []
                info = []
                prefixes = []
                for c, q in zip(cues, qs):
                    reviewed = panel["details"][c]
                    ranked = list(
                        dict.fromkeys(
                            [
                                *panel["words"][c],
                                *reviewed["model_specific"].get(model, []),
                                *reviewed["shared_ranking"],
                                *terms,
                            ]
                        )
                    )
                    # Prioritize expensive remaining words by an admissible first-token upper bound at this query.
                    scores, _, _, _ = sub.forward([sub.prompt(h, q)])
                    law = scores.double().softmax(-1)[0]
                    bound_words = ranked[len(panel["words"][c]) :]
                    roots = [sorted({s[0] for s in sub.native(w)}) for w in bound_words]
                    nmax = max(map(len, roots))
                    idx = tensor([ls + [0] * (nmax - len(ls)) for ls in roots], torch.long)
                    live = tensor([[1] * len(ls) + [0] * (nmax - len(ls)) for ls in roots])
                    caps = (law[idx] * live).sum(-1)
                    tie = sorted(
                        range(len(bound_words)), key=lambda z: (len(bound_words[z]), bound_words[z])
                    )
                    order = tensor(tie, torch.long)[
                        caps[tie].argsort(descending=True, stable=True)
                    ].tolist()
                    ordered = panel["words"][c] + [bound_words[j] for j in order]
                    probabilities = []
                    scored = []
                    trace = []
                    for budget in sorted(set([len(panel["words"][c]), 16, 32, 64, 128])):
                        block = ordered[len(scored) : budget]
                        for start in range(0, len(block), 16):
                            w = block[start : start + 16]
                            probs = sub.measure(h, complete, apos, [q], [w], group=1)["p"][0]
                            probabilities.append(probs)
                            scored.extend(w)
                        mass = float(torch.cat(probabilities).sum())
                        if mass > 1 + 2e-5:
                            raise ValueError(("independently batched mass", model, c, mass))
                        trace.append([len(scored), mass])
                        if 1 - mass <= 0.20:
                            break
                    words.append(scored)
                    curves.append(torch.cat(probabilities))
                    info.append(trace)
                # Exhaustively measure the two prespecified reference cues, independent of stopping.
                full = []
                for j in (2, 4):  # key and chef in the twelve-cue gallery
                    columns = []
                    for k in range(0, len(terms), 24):
                        w = terms[k : k + 24]
                        columns.append(sub.measure(h, complete, apos, [qs[j]], [w], group=1)["p"][0])
                    full.append(torch.cat(columns))
                full = torch.stack(full)
                assert full.sum(1).max() <= 1 + 2e-5
                checkpoint(
                    dst.with_suffix(".npz"), full=full, **{f"c{j}": p for j, p in enumerate(curves)}
                )
                put(
                    dst.with_suffix(".json"),
                    dict(
                        family=f["id"],
                        arm=arm,
                        model=model,
                        cues=cues,
                        words=words,
                        budgets=info,
                        full_cues=["key", "chef"],
                        full_terms=terms,
                        factual=answer,
                        device=device,
                    ),
                )
                print(model, "adaptive and exhaustive", f["id"], arm, flush=True)
    elif mode == "cases":
        for f in subjects[:4]:
            ai, pr = assignment(f)
            cues = CFG["extended"]
            menus = [panel["words"][c] for c in cues]
            for r in (0, 1):
                for arm in ("AB", "BA"):
                    dst = OUT / "examples" / model / f"{f['id']}_{r}_{arm}"
                    if dst.with_suffix(".json").exists() and dst.with_suffix(".npz").exists():
                        continue
                    h, complete, apos, qs, row, canon = condition(sub, f, r, arm, 8, ai, pr, cues)
                    res = sub.measure(h, complete, apos, qs, menus)
                    draws = sample(
                        sub, [sub.prompt(h, q) for q in qs], 0.0, seed(str(dst.name)), limit=9
                    )
                    checkpoint(dst.with_suffix(".npz"), p=res["p"], bins=res["bins"])
                    put(
                        dst.with_suffix(".json"),
                        dict(
                            cues=cues,
                            words=menus,
                            model=model,
                            family=f["id"],
                            r=r,
                            arm=arm,
                            greedy=draws,
                            factual=sub.natural(row, canon),
                        ),
                    )
            print(model, "case galleries", f["id"], flush=True)
    else:
        raise ValueError(mode)


def auxiliary(args, device):
    if args[0] == "precision":
        precision(args[1], args[2], device)
    elif args[0] == "sampling":
        sampling(args[1], device)
    else:
        raise ValueError(args)
