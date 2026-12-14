"""Retrieve measurements with exact natural-answer and token-alignment eligibility."""

from .common import *
from .design import assignment, PRIMARY, LAGS
from .statistics import coarsen


class Family:
    def __init__(self, model, f):
        self.f = f
        self.model = model
        dst = OUT / "cohorts" / model / f["id"]
        self.meta = read(dst.with_suffix(".json"))
        self.arrays = load_arrays(dst.with_suffix(".npz"))
        self.ai, self.pr = assignment(f)
        self.lookup = {}
        for i, row in enumerate(self.meta["rows"]):
            key = tuple(row[k] for k in ("arm", "r", "lag", "anchor", "prompt", "suffix"))
            self.lookup[key] = i
        assert len(self.lookup) == len(self.meta["rows"])

    def ix(self, arm, r=0, lag=8, ai=None, pr=None, suffix="standard"):
        return self.lookup[
            (arm, r, lag, self.ai if ai is None else ai, self.pr if pr is None else pr, suffix)
        ]

    def get(self, arm, r=0, lag=8, ai=None, pr=None, suffix="standard", field="p"):
        return self.arrays[field][self.ix(arm, r, lag, ai, pr, suffix)]

    def good(self, arms, r, lag=8, ai=None, pr=None, suffix="standard"):
        keys = (
            "native_multiset",
            "turn_multiset",
            "neutral_hash",
            "question_offset",
            "answer_offset",
            "native_length",
            "probe_offsets",
        )
        rows = [self.meta["rows"][self.ix(a, r, lag, ai, pr, suffix)] for a in arms]
        return all(u["factual"]["exact"] and all(u[k] == rows[0][k] for k in keys) for u in rows)

    def eligible(self):
        return all(self.good(PRIMARY, r) for r in (0, 1))


def history_features():
    meta = read(OUT / "history_features.json")
    a = load_arrays(OUT / "history_features.npz")
    return {tuple(k): {n: v[i] for n, v in a.items()} for i, k in enumerate(meta["ids"])}


def time_data(group, text, matched=True):
    ys = []
    inputs = []
    ids = []
    for g in group:
        if ("AB", 0, 64, g.ai, g.pr, "standard") not in g.lookup:
            continue
        if matched and not all(g.good(("AB", "BA"), 0, t) for t in LAGS):
            continue
        vals = []
        for t in LAGS:
            a, b = (coarsen(g.get(arm, lag=t)).sqrt() for arm in ("AB", "BA"))
            vals.append((a - b).flatten())
        ys.append(torch.stack(vals))
        ids.append(g.f["id"])
        a = text[g.f["id"], 0, "AB"]["full"]
        b = text[g.f["id"], 0, "BA"]["full"]
        gen = torch.Generator(device=GPU).manual_seed(SEED + 17)
        mat = torch.randn(len(a), 6, generator=gen, device=GPU, dtype=torch.double)
        inputs.append((a - b) @ mat)
    if not ys:
        return None
    return dict(ids=ids, y=torch.stack(ys), x=torch.stack(inputs))
