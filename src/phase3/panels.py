"""Build vocabularies from discovery only; report coverage on separate validation texts."""

from collections import defaultdict
from .common import *
from .material import *


def samples(model, phase):
    paths = sorted((OUT / "discovery" / model).glob(phase + "_*.json"))
    for path in paths:
        block = read(path)
        for r in block["records"]:
            yield dict(**r, context=block["context"], prompt=block["prompt"], temp=block["temperature"])


def lemma(w, lexicon):
    exceptions = {
        "mice": "mouse",
        "feet": "foot",
        "teeth": "tooth",
        "children": "child",
        "leaves": "leaf",
        "wolves": "wolf",
        "men": "man",
        "women": "woman",
        "better": "good",
        "went": "go",
        "geese": "goose",
    }
    if w in exceptions:
        return exceptions[w]
    possibilities = []
    if w.endswith("ies"):
        possibilities.append(w[:-3] + "y")
    if w.endswith("s") and not w.endswith("ss"):
        possibilities.extend((w[:-1], w[:-2]))
    for ending in ("ing", "ed"):
        if w.endswith(ending):
            stem = w[: -len(ending)]
            possibilities.extend(
                (stem, stem + "e", stem[:-1] if len(stem) > 2 and stem[-1] == stem[-2] else stem)
            )
    return next((s for s in possibilities if s in lexicon), w)


def run(opts, device):
    action = opts[0]
    models = ("qwen", "phi")
    if action == "transfer":
        from .secondary import lexical

        result = lexical()
        put(OUT / "development_transfer.json", result)
        return
    if action == "expand":
        output = {}
        for m in models:
            rows = list(samples(m, "seed"))
            assert len(rows) == 144 * 30
            freq = counts(
                [canonical(r["text"]) for r in rows if r["stop"] and valid_form(canonical(r["text"]))]
            )
            output[m] = [w for w in freq if w not in SEEDS and " " not in w][:24]
        put(OUT / "expansion_cues.json", output)
        return
    if action == "make":
        stores = {}
        forms_by_word = defaultdict(set)
        by_model = {}
        ranks = {}
        frontiers = {}
        for model in models:
            seeds = list(samples(model, "seed"))
            exp = list(samples(model, "expand"))
            assert len(exp) == 24 * 18
            words = lambda rr: [
                canonical(r["text"]) for r in rr if r["stop"] and valid_form(canonical(r["text"]))
            ]
            freq = counts(words(seeds + exp))
            ranks[model] = freq
            first = set(words(seeds))
            last = set(words(exp))
            frontiers[model] = dict(
                initial=len(first),
                wave_unique=len(last),
                new=len(last - first),
                fraction_new_types=len(last - first) / max(len(last), 1),
            )
            by_model[model] = list(freq)
            bycue = {}
            for c in SEEDS + read(OUT / "expansion_cues.json")[model]:
                bycue[c] = list(counts(words([r for r in seeds + exp if r["cue"] == c])))
            stores[model] = bycue
            for r in seeds + exp:
                w = canonical(r["text"])
                if r["stop"] and valid_form(w):
                    forms_by_word[w].add(r["text"])
        union = sorted(set(by_model["qwen"]) | set(by_model["phi"]))
        targets = list(
            dict.fromkeys(OLD + CORE + [w for c in CORE for m in models for w in stores[m][c][:3]])
        )
        top = list(dict.fromkeys(CORE + [w for m in models for w in by_model[m]]))
        # Interleave equal rank from each subject after the original panel for nested comparisons.
        merged = list(
            dict.fromkeys(
                OLD + CORE + [w for pair in zip(by_model["qwen"], by_model["phi"]) for w in pair] + top
            )
        )
        put(
            OUT / "vocabulary.json",
            dict(
                initial=SEEDS,
                core=CORE,
                targets=targets,
                by_model=by_model,
                union=union,
                intersection=sorted(set(by_model["qwen"]) & set(by_model["phi"])),
                by_cue=stores,
                nested=merged,
                surfaces={w: sorted(v) for w, v in forms_by_word.items()},
                growth=frontiers,
            ),
        )
        print(
            "frozen vocabulary candidates",
            len(union),
            "scored panel",
            len(targets),
            "growth",
            frontiers,
            flush=True,
        )
        return
    if action != "validate":
        raise ValueError(action)
    v = read(OUT / "vocabulary.json")
    rows = []
    summary = {}
    morph = set(v["union"]) | set(SEEDS)
    for m in models:
        rr = list(samples(m, "validate"))
        assert len(rr) == 144 * 9
        for r in rr:
            w = canonical(r["text"])
            ok = r["stop"] and valid_form(w)
            c = r["cue"]
            vals = {
                "old": w in OLD,
                "model_lexicon": w in v["by_model"][m],
                "other": w in v["by_model"][models[1 - models.index(m)]],
                "union": w in v["union"],
                "intersection": w in v["intersection"],
                "scored": w in v["targets"],
                "cue_specific": w in v["by_cue"][m][c],
                "raw_surface": r["text"] in v["surfaces"].get(w, []),
                "one_word": w in v["union"] and " " not in w,
                "lemma": lemma(w, morph) in {lemma(a, morph) for a in v["by_cue"][m][c]},
            }
            rows.append(
                dict(
                    model=m,
                    cue=c,
                    domain=DOMAIN[c],
                    context=r["context"],
                    temperature=r["temp"],
                    valid=int(ok),
                    **{k: int(ok and b) for k, b in vals.items()},
                )
            )
        sub = [r for r in rows if r["model"] == m]
        summary[m] = {}
        for temp in (0, 0.7, 1):
            tt = [r for r in sub if r["temperature"] == temp]
            summary[m][str(temp)] = {
                k: boot([float(tensor([r[k] for r in tt if r["cue"] == c]).mean()) for c in SEEDS])
                for k in ("valid", *vals)
            }
    write_rows(OUT / "validation_coverage.csv", rows)
    put(OUT / "validation_coverage.json", summary)
    print(
        {
            m: [(k, v["union"]["mean"], v["old"]["mean"]) for k, v in tab.items()]
            for m, tab in summary.items()
        }
    )
