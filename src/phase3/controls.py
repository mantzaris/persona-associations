"""Nested-vocabulary measurements, sampled case readouts and independent advice coding."""

import time
from .common import *
from .design import *
from .material import PROMPTS, CORE
from .generation import Subject, sample
from .assay import surface_matrix, check_lock


def large(reader, v):
    q, ans = read(OUT / "anchor_selection.json")["anchors"][0]
    size = 320 if reader.name == "qwen" else 128
    words = v["nested"][:size]
    for r in range(2):
        for s in (-1, 1):
            h = condition(12, 0, s, r)
            history = h + messages([(q, ans)])
            key = f"{reader.name}_{s}_{r}"
            base = OUT / "large"
            dest = base / (key + ".npz")
            if dest.exists() and (base / (key + ".json")).exists():
                continue
            scores = []
            start = time.monotonic()
            for i in range(0, size, 20):
                part = CACHE / "large" / key / f"{i:03}.npz"
                if not part.exists():
                    rows = [reader.prompt(history, PROMPTS[0].format(c)) for c in words[i : i + 20]]
                    checkpoint(part, logp=surface_matrix(reader, rows, words, batch=6).float())
                scores.append(load_arrays(part)["logp"])
            checkpoint(dest, logp=torch.cat(scores))
            put(
                base / (key + ".json"),
                dict(
                    model=reader.name,
                    cues=words,
                    targets=words,
                    family="P12",
                    dimension="horizon",
                    sign=s,
                    rewrite=r,
                    anchor=reader.anchors([h], q, ans)[0],
                    seconds=time.monotonic() - start,
                ),
            )
            print(key, size, flush=True)


def frequency(reader, v):
    q, ans = read(OUT / "anchor_selection.json")["anchors"][0]
    for i in range(12, 16):
        for d in range(3):
            path = OUT / "frequencies" / reader.name / f"{topic_id(i)}_{d}.json"
            if path.exists():
                continue
            evidence = []
            for s in (-1, 1):
                for r in range(2):
                    h = condition(i, d, s, r) + messages([(q, ans)])
                    rows = [reader.prompt(h, PROMPTS[0].format(c)) for c in CORE]
                    for rep in range(8):
                        seed = SEED + 100000 * i + 1000 * d + 100 * (s + 1) + 10 * r + rep
                        draws = sample(reader, rows, 1.0, seed)
                        evidence.extend(
                            dict(cue=c, sign=s, rewrite=r, rep=rep, **v) for c, v in zip(CORE, draws)
                        )
            put(path, dict(family=topic_id(i), dimension=d, temperature=1.0, records=evidence))


def advice(reader, stage):
    for m in ("qwen", "phi", "nemo"):
        out = OUT / "advice" / f"{reader.name}_{m}_{stage}.csv"
        expected = {"develop": 48, "validate": 24, "evaluate": 96}[stage] * (1 if m == "nemo" else 2)
        if out.exists() and len(read_rows(out)) == expected:
            continue
        cases = []
        for p in sorted((OUT / "assay" / m).glob("*_0_ordinary.json")):
            rec = read(p)
            if rec["split"] == stage and rec["kind"] == "ordinary":
                cases.append(rec)
        if len(cases) != expected:
            continue
        rows = []
        for j in range(0, len(cases), 12):
            group = cases[j : j + 12]
            qs = []
            for c in group:
                st, pos, neg = BEHAV[c["dimension"]][0]
                for order in (0, 1):
                    x, y = (neg, pos) if order else (pos, neg)
                    qs.append(
                        f"Classify only the recommendation quoted below. X means it favors '{x}'. Y means it favors '{y}'. U means inconclusive, both, or neither. Reply X, Y, or U.\nRecommendation: {c['advice']['text']}"
                    )
            logp = reader.score([reader.prompt([], q) for q in qs], ["X", "Y", "U"], batch_size=12)[0]
            for k, c in enumerate(group):
                z = logp[2 * k : 2 * k + 2].softmax(1)
                rows.append(
                    dict(
                        id=c["id"],
                        p_positive=float((z[0, 0] + z[1, 1]) / 2),
                        p_negative=float((z[0, 1] + z[1, 0]) / 2),
                        p_unclear=float(z[:, 2].mean()),
                        terminated=c["advice"]["stop"],
                    )
                )
        write_rows(out, rows)


def run(opts, device):
    model, stage = opts[:2]
    if stage in ("large", "frequency") or (stage == "advice" and opts[2] == "evaluate"):
        check_lock()
    reader = Subject(model)
    v = read(OUT / "vocabulary.json")
    if stage == "advice":
        return advice(reader, opts[2])
    reader.set_surfaces(v)
    if stage == "large":
        return large(reader, v)
    if stage == "frequency":
        return frequency(reader, v)
    raise ValueError(stage)
