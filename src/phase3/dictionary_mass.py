"""Score the entire original organic dictionary on independent discovery-validation prompts."""

import time
from .common import *
from .material import CORE, OLD, DISC_CONTEXTS, PROMPTS, messages
from .assay import surface_matrix
from .generation import Subject
from .panels import samples
from .theory import leader_certificates

CONTEXTS = ("validation1", "validation2", "validation3")


def run(opts, device):
    model = opts[0]
    v = read(OUT / "vocabulary.json")
    terms = list(dict.fromkeys([*OLD, *v["targets"], *v["union"]]))
    sub = Subject(model)
    sub.set_surfaces(v)
    assert set(terms).issubset(sub.surfaces)
    registered = read(OUT / f"events_{model}.json")["events"]
    additional = {}
    for w in terms:
        sequences = [list(seq) + [sub.end] for seq in sub.events(w)]
        if w in registered:
            assert sequences == registered[w]
        else:
            additional[w] = sequences
    put(OUT / "dictionary_mass" / model / "additional_events.json", additional)
    for ctx in CONTEXTS:
        path = OUT / "dictionary_mass" / model / ctx
        if path.with_suffix(".json").exists() and path.with_suffix(".npz").exists():
            continue
        start = time.monotonic()
        h = messages(DISC_CONTEXTS[ctx])
        rows = [sub.prompt(h, PROMPTS[3].format(c)) for c in CORE]
        lp = surface_matrix(sub, rows, terms, batch=6).float()
        assert torch.isfinite(lp).all() and all(lp.double().exp().sum(-1) < 1.0001)
        checkpoint(path.with_suffix(".npz"), logp=lp)
        put(
            path.with_suffix(".json"),
            dict(
                model=model,
                context=ctx,
                cues=CORE,
                terms=terms,
                prompt=3,
                seconds=time.monotonic() - start,
                device=device,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            ),
        )
        print(model, ctx, len(CORE), len(terms), flush=True)


def summarize():
    v = read(OUT / "vocabulary.json")
    out = {}
    for model in ("qwen", "phi", "nemo"):
        registry = read(OUT / f"events_{model}.json")["events"]
        registry.update(read(OUT / "dictionary_mass" / model / "additional_events.json"))
        observed = list(samples(model, "validate"))
        supports = {"old": OLD, "scored": v["targets"], "organic": v["union"]}
        by_menu = {}
        for name, named in supports.items():
            ids = {tuple(seq) for word in named for seq in registry[word]}
            mass = []
            empirical = []
            certified = []
            for ctx in CONTEXTS:
                source = OUT / "dictionary_mass" / model / ctx
                meta = read(source.with_suffix(".json"))
                assert meta["cues"] == CORE and meta["prompt"] == 3
                table = load_arrays(source.with_suffix(".npz"))["logp"].double().exp()
                lookup = {w: j for j, w in enumerate(meta["terms"])}
                named_p = table[:, [lookup[w] for w in named]]
                mass.append(named_p.sum(1))
                certified.append(leader_certificates(named_p).double())
                draws = {r["cue"]: r for r in observed if r["temp"] == 1 and r["context"] == ctx}
                empirical.append(tensor([tuple(draws[c]["ids"]) in ids for c in CORE]))
            p = torch.stack(mass)
            hits = torch.stack(empirical)
            by_menu[name] = dict(
                mean_mass=boot(p.mean(0)),
                fixed_event_leader=boot(torch.stack(certified).mean(0)[:, 0]),
                expanded_spelling_leader=boot(torch.stack(certified).mean(0)[:, 1]),
                empirical_exact=boot(hits.mean(0)),
                empirical_minus_probability=boot((hits - p).mean(0)),
                by_cue={c: float(p[:, i].mean()) for i, c in enumerate(CORE)},
            )
        out[model] = by_menu
    put(OUT / "dictionary_mass_summary.json", out)
    return out
