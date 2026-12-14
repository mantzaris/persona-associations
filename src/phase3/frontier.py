"""Budgeted organic vocabulary growth using only prior development responses as new cues."""

import time
from .common import *
from .material import *
from .panels import samples
from .discover import tag
from .generation import Subject, sample

MAX_ADDITIONAL = 6
STOP_FRACTION = 0.03
BATCH = 24


def words(rows):
    return [canonical(r["text"]) for r in rows if r["stop"] and valid_form(canonical(r["text"]))]


def initial(model):
    rows = list(samples(model, "seed")) + list(samples(model, "expand"))
    assert len(rows) == 4320 + 432
    return words(rows), set(SEEDS) | set(read(OUT / "expansion_cues.json")[model])


def run(opts, device):
    model = opts[0]
    assert model in ("qwen", "phi")
    observed, elicited = initial(model)
    sub = Subject(model)
    paths = []
    consecutive = 0
    start = time.monotonic()
    for k in range(1, MAX_ADDITIONAL + 1):
        prior = set(observed)
        cues = [w for w in counts(observed) if w not in elicited and " " not in w][:BATCH]
        if not cues:
            break
        path = OUT / "frontier" / model / f"wave_{k:02}.json"
        paths.append(path)
        if path.exists():
            rec = read(path)
            assert rec["cues"] == cues
        else:
            vals = []
            clock = time.monotonic()
            for ctx in ("inventory", "postcard"):
                h = messages(DISC_CONTEXTS[ctx])
                for j in (0, 1, 2):
                    inputs = [sub.prompt(h, PROMPTS[j].format(c)) for c in cues]
                    for level, temp in enumerate((0.0, 0.7, 1.0)):
                        seed = tag(f"{SEED} frontier {model} {k} {ctx} {j} {level}")
                        for cue, val in zip(cues, sample(sub, inputs, temp, seed), strict=True):
                            vals.append(dict(cue=cue, context=ctx, prompt=j, temp=temp, **val))
            rec = dict(cues=cues, model=model, wave=k, records=vals, seconds=time.monotonic() - clock)
            put(path, rec)
        new = words(rec["records"])
        assert len(rec["records"]) == len(cues) * 18
        rate = float(tensor([w not in prior for w in new]).sum() / len(rec["records"]))
        consecutive = consecutive + 1 if rate <= STOP_FRACTION else 0
        elicited.update(cues)
        observed.extend(new)
        print(model, k, len(set(new) - prior), round(rate, 4), flush=True)
        if consecutive == 2:
            break
    put(
        OUT / "resources" / f"discovery_{model}_frontier.json",
        dict(
            stage="frontier",
            seconds=sum(read(p)["seconds"] for p in paths),
            latest_invocation_seconds=time.monotonic() - start,
            waves=len(paths),
            forward_tokens=sub.forward_tokens,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            device=device,
        ),
    )


def summarize():
    supports = {}
    growth = {}
    for model in ("qwen", "phi"):
        observed, used = initial(model)
        support = set(observed)
        supports[model] = [support.copy()]
        runs = []
        consecutive = 0
        for p in sorted((OUT / "frontier" / model).glob("wave_*.json")):
            r = read(p)
            k = len(runs) + 1
            expected = [w for w in counts(observed) if w not in used and " " not in w][:BATCH]
            assert r["wave"] == k and r["cues"] == expected and consecutive < 2
            vals = words(r["records"])
            novel = set(vals) - support
            rate = float(tensor([w not in support for w in vals]).sum() / len(r["records"]))
            consecutive = consecutive + 1 if rate <= STOP_FRACTION else 0
            used.update(r["cues"])
            observed.extend(vals)
            support.update(vals)
            supports[model].append(support.copy())
            runs.append(
                dict(
                    wave=k,
                    new_cues=len(expected),
                    draws=len(r["records"]),
                    novel_types=len(novel),
                    novel_draw_fraction=rate,
                    support=len(support),
                )
            )
        remaining = [w for w in support if w not in used and " " not in w]
        assert len(runs) == MAX_ADDITIONAL or consecutive == 2 or not remaining
        growth[model] = dict(
            waves=runs,
            stop="two low-yield waves"
            if consecutive == 2
            else "wave budget"
            if len(runs) == MAX_ADDITIONAL
            else "empty frontier",
        )
    coverage = {}
    for model in ("qwen", "phi", "nemo"):
        data = list(samples(model, "validate"))
        bywave = []
        for k in range(max(len(v) for v in supports.values())):
            joint = set.union(*(v[min(k, len(v) - 1)] for v in supports.values()))
            scores = {}
            for temp in (0, 0.7, 1.0):
                hits = {cue: [] for cue in SEEDS}
                for r in data:
                    if r["temp"] == temp:
                        w = canonical(r["text"])
                        hits[r["cue"]].append(bool(r["stop"] and valid_form(w) and w in joint))
                scores[str(temp)] = boot([float(tensor(x).mean()) for x in hits.values()])
            bywave.append(dict(additional_waves=k, union_size=len(joint), coverage=scores))
        coverage[model] = bywave
    result = dict(
        growth=growth,
        independent_validation=coverage,
        stopping_fraction=STOP_FRACTION,
        maximum_additional_waves=MAX_ADDITIONAL,
    )
    put(OUT / "frontier_summary.json", result)
    return result
