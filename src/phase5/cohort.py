"""Selection by exact factual answer and matched native inputs, independent of outcomes."""

from .design import PRIMARY
from .common import *


class Family:
    def __init__(self, model, f, lane="core"):
        self.f = f
        self.model = model
        dest = OUT / lane / model / f["id"]
        self.meta = read(dest.with_suffix(".json"))
        self.arr = load_arrays(dest.with_suffix(".npz"))
        self.idx = {tuple(row["call"]): i for i, row in enumerate(self.meta["rows"])}
        assert len(self.idx) == len(self.meta["rows"])

    def indices(self, arms=PRIMARY, rs=(0, 1), lag=8, ai=None, pr=None, suffix="standard"):
        i = self.f["index"]
        a = i % 2 if ai is None else ai
        q = (i // 2) % 2 if pr is None else pr
        return [[self.idx[r, arm, lag, a, q, suffix] for arm in arms] for r in rs]

    def get(self, field="p", **kw):
        return self.arr[field][tensor(self.indices(**kw), torch.long)]

    def eligible(self, **kw):
        return all(self.meta["rows"][ix]["exact"] for row in self.indices(**kw) for ix in row)
