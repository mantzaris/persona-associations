"""Allocate vocabulary scoring by prior free associates and native first-token upper bounds."""

import re, time
from .common import *
from .design import bound_ids, assignment
from phase3.material import messages, canonical
from .engine import Reader

GUIDES = {
    "banana": "fruit yellow peel monkey apple potassium bunch ripe tropical sweet plantain banana",
    "fruit": "apple banana orange sweet tree berry grapes pear juicy fresh",
    "key": "lock door keys metal open house piano security",
    "lock": "key door secure safety combination locked padlock metal",
    "chef": "kitchen cook food cooking hat restaurant apron culinary",
    "kitchen": "cooking chef food stove cook home counter oven",
    "piano": "keys music instrument keyboard melody black white note",
    "music": "sound melody rhythm song notes harmony instrument piano",
    "river": "water flow stream bank current blue lake flowing",
    "trust": "honesty faith loyalty reliable confidence belief friend bond",
    "memory": "recall remember brain past nostalgia forget recollection childhood",
    "uncertainty": "doubt fear unknown risk ambiguity change anxiety question",
}


def roots(sub, words):
    return [sorted({path[0] for path in sub.native(word)}) for word in words]


def rootlaw(sub, rows):
    out = []
    for k in range(0, len(rows), 2):
        value, _, _, _ = sub.forward(rows[k : k + 2])
        out.append(value.double().softmax(-1))
    return torch.cat(out)


def build_panel(model):
    sub = Reader(model, "bf16" if model == "nemo" else "fp32")
    legacy = read(PRIOR / "vocabulary.json")
    cues = CFG["extended"]
    terms = legacy["union"]
    orig = roots(sub, terms)
    mx = max(map(len, orig))
    ix = tensor([a + [0] * (mx - len(a)) for a in orig], torch.long)
    mask = tensor([[1] * len(a) + [0] * (mx - len(a)) for a in orig])
    states = []
    means = []
    for f in families("development", model)[:2]:
        ai, pr = assignment(f)
        for arm in ("AB", "BA"):
            h, _, complete, canon, _ = bound_ids(sub, f, 0, arm, 8, ai, pr, "standard")
            hist = h + messages([CFG["anchors"][ai]])
            questions = [CFG["prompts"][pr].format(c) for c in cues]
            rows = [sub.prompt(hist, q) for q in questions]
            laws = rootlaw(sub, rows)
            states.append(
                (hist, complete, len(complete) - 1 - complete[::-1].index(sub.end) - 1, questions)
            )
            means.append(laws)
    average = torch.stack(means).mean(0)
    vals = (average[:, ix] * mask).sum(-1)
    candidates = []
    for i, c in enumerate(cues):
        # Ties in a prefix upper bound favor short, common words with unambiguous spellings.
        tie = sorted(range(len(terms)), key=lambda j: (len(terms[j]), terms[j]))
        order = tensor(tie, torch.long)[vals[i, tie].argsort(descending=True, stable=True)].tolist()
        new = []
        for tok in average[i].topk(55).indices.tolist():
            word = canonical(sub.tok.decode([tok]))
            if re.fullmatch("[a-z]{2,18}", word) and word not in new:
                new.append(word)
        prior = legacy["by_cue"].get(model, {}).get(c, [])
        menu = list(
            dict.fromkeys([*GUIDES[c].split(), *prior[:10], *(terms[j] for j in order[:24]), *new[:12]])
        )
        candidates.append(menu)
    scores = []
    for h, completed, apos, questions in states:
        columns = []
        for start in range(0, max(map(len, candidates)), 12):
            panels = [v[start : start + 12] for v in candidates]
            kept = [i for i, w in enumerate(panels) if w]
            if not kept:
                continue
            res = sub.measure(
                h, completed, apos, [questions[i] for i in kept], [panels[i] for i in kept]
            )
            cols = torch.zeros(len(cues), 12, device=GPU, dtype=torch.double)
            cols[kept, : res["p"].shape[1]] = res["p"]
            columns.append(cols)
        scores.append(torch.cat(columns, 1))
    p = torch.stack(scores)
    assert p.sum(-1).max() < 1.00001
    put(
        OUT / f"panel_{model}.json",
        dict(
            model=model,
            scope="first two development topics, two orders each",
            cues=cues,
            candidates=candidates,
            legacy_dictionary=len(terms),
            cell_count=len(states),
        ),
    )
    checkpoint(OUT / f"panel_{model}.npz", p=p)
    print(model, "development menu scoring", len(states), len(cues), flush=True)


def combine():
    names = ("qwen", "phi")
    rec = {m: read(OUT / f"panel_{m}.json") for m in names}
    arr = {m: load_arrays(OUT / f"panel_{m}.npz")["p"].mean(0) for m in names}
    words = {}
    detail = {}
    locked = {}
    for i, c in enumerate(CFG["extended"]):
        common = sorted(set.intersection(*(set(rec[m]["candidates"][i]) for m in names)))
        by = {m: {w: arr[m][i, j] for j, w in enumerate(rec[m]["candidates"][i])} for m in names}
        v = torch.stack([torch.stack([by[m][w] for w in common]) for m in names])
        order = v.mean(0).argsort(descending=True, stable=True)
        ranked = [common[j] for j in order.tolist()]
        k = min(len(ranked), 16)
        curve = []
        for n in [4, 8, 12, 16]:
            curve.append(v[:, order[:n]].sum(1).tolist())
            if min(curve[-1]) >= 0.80:
                k = min(k, n)
                break
        words[c] = ranked[:k]
        detail[c] = dict(
            shared_ranking=ranked,
            mean_mass_by_budget=curve,
            model_specific={
                m: [
                    rec[m]["candidates"][i][j]
                    for j in arr[m][i, : len(rec[m]["candidates"][i])]
                    .argsort(descending=True, stable=True)[:16]
                    .tolist()
                ]
                for m in names
            },
        )
    put(
        OUT / "panel.json",
        dict(
            cues=CFG["core"],
            extended=CFG["extended"],
            words=words,
            details=detail,
            rule="rank common candidates by equal-model development mass; first budget 4/8/12/16 reaching 80% on both, otherwise 16; absolute complete terminated events",
            legacy=1614,
        ),
    )
    print("frozen named panel widths", {c: len(v) for c, v in words.items()})


def panel(args, device):
    if args[0] == "combine":
        combine()
    else:
        build_panel(args[0])
