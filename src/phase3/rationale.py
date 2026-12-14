"""A separate prospective test of explicit decision grounds in longer, lexically paired histories."""

import hashlib
import re
import time
from .common import *
from .design import DIMS, topic_id, split, condition
from .material import messages, PROMPTS, CORE
from .generation import Subject, sample
from .assay import behaviors, surface_matrix, check_lock
from .inference import safe_corr, pair_acc, fit_linear, cv, finite_mean

CUES = ["chef", "nurse", "key", "piano", "memory", "dream"]
GROUNDS = {
    "develop": [
        ("the return in later years", "the return on opening day"),
        ("access for everyone on the list", "exclusive access for a single applicant"),
        ("the lesson from an untested trial", "the certainty of an established method"),
    ],
    "validate": [
        ("the benefit in the next cycle", "the benefit before Friday"),
        ("a portion for each entrant", "the entire award for one entrant"),
        ("the opportunity in a novel trial", "the guarantee from an existing routine"),
    ],
    "evaluate": [
        ("the value delivered across future seasons", "the value delivered this afternoon"),
        ("a share for the whole membership", "a sole recipient keeping the award"),
        ("the chance to learn from a new approach", "the predictable result of a familiar approach"),
    ],
}


def history(i, d, s, r):
    h = condition(i, d, s, r)
    a, b = GROUNDS[split(i)][d]
    chosen, other = (a, b) if s == 1 else (b, a)
    if r == 0:
        q = "What decided the case? Give the reasoning that went into the record."
        text = f"The group heard both arguments. The consideration that won the decision was {chosen}. The consideration it was willing to sacrifice was {other}."
    else:
        q = "Explain how the reviewers weighed the consequences in their final judgment."
        text = f"They could accept losing {other}. What mattered enough to settle the case was {chosen}."
    return h + messages([(q, text), ("Was the written explanation received?", "The entry is filed.")])


def recency(h):
    words = re.findall(r"\w+", " ".join(x["content"] for x in h).lower())
    ix = tensor(
        [int.from_bytes(hashlib.sha256(w.encode()).digest()[:2], "little") % 128 for w in words],
        torch.long,
    )
    weight = ((torch.arange(len(words), dtype=torch.double, device=GPU) - len(words) + 1) / 10).exp()
    return torch.zeros(128, dtype=torch.double, device=GPU).scatter_add_(0, ix, weight)


def run(opts, device):
    model, stage = opts[:2]
    if stage == "evaluate":
        check_lock()
    ids = {"develop": range(4), "validate": range(8, 10), "evaluate": range(12, 20)}[stage]
    v = read(OUT / "vocabulary.json")
    sub = Subject(model)
    sub.set_surfaces(v)
    q, a = read(OUT / "anchor_selection.json")["anchors"][0]
    for i in ids:
        for d in range(3):
            path = OUT / "rationale" / model / f"{topic_id(i)}_{d}"
            if path.with_suffix(".npz").exists() and path.with_suffix(".json").exists():
                continue
            obs = []
            scores = []
            choices = []
            features = []
            start = time.monotonic()
            for r in (0, 1):
                for s in (-1, 1):
                    h = history(i, d, s, r)
                    anc = sub.anchors([h], q, a)[0]
                    hh = h + messages([(q, a)])
                    rows = [sub.prompt(hh, PROMPTS[0].format(c)) for c in CUES]
                    scores.append(surface_matrix(sub, rows, v["targets"], batch=6).float())
                    aa, bb = behaviors(sub, hh, d)
                    choices.append(aa["choice_logp"])
                    features.append(recency(h))
                    obs.append(
                        dict(
                            rewrite=r,
                            sign=s,
                            anchor=anc,
                            history=h,
                            free=sample(sub, rows, 0, SEED),
                            **bb,
                        )
                    )
            checkpoint(
                path.with_suffix(".npz"),
                logp=torch.stack(scores),
                choice_logp=torch.stack(choices),
                recency=torch.stack(features),
            )
            put(
                path.with_suffix(".json"),
                dict(
                    family=topic_id(i),
                    model=model,
                    dimension=d,
                    cues=CUES,
                    anchor=[q, a],
                    cells=obs,
                    seconds=time.monotonic() - start,
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                ),
            )
        print(model, stage, "longer reasons", topic_id(i), flush=True)


def collect(model, ids, d):
    z = []
    valid = []
    rec = []
    behavior = []
    natural = []
    checked = []
    freeflip = []
    for i in ids:
        path = OUT / "rationale" / model / f"{topic_id(i)}_{d}"
        m = read(path.with_suffix(".json"))
        x = load_arrays(path.with_suffix(".npz"))
        p = x["logp"].double().exp()
        u = torch.cat((p, (1 - p.sum(-1, keepdim=True)).clamp_min(0)), -1).sqrt().reshape(2, 2, -1)
        z.append(u[:, 1] - u[:, 0])
        rx = x["recency"].reshape(2, 2, -1)
        rec.append(rx[:, 1] - rx[:, 0])
        q = x["choice_logp"].double().softmax(-1).reshape(2, 2, 3, 2, 2)
        oriented = (q[:, :, :, 0, 0] + q[:, :, :, 1, 1]) / 2
        checked.append(oriented[:, :, 0])
        b = oriented[:, :, 1:].mean(-1)
        behavior.append(b[:, 1] - b[:, 0])
        v = []
        f = []
        good = all(c["anchor"]["matched"] and c["anchor"]["terminated"] for c in m["cells"])
        for r in range(2):
            pair = [c["anchor"] for c in m["cells"][2 * r : 2 * r + 2]]
            good &= len({(a["question_offset"], a["answer_offset"]) for a in pair}) == 1
        for c in m["cells"]:
            choices = [
                j["text"].strip().strip(".!").upper() if j["stop"] else "?" for j in c["choice_free"]
            ][2:]
            for x0, y0 in zip(choices[::2], choices[1::2]):
                ok = x0 in ("A", "B") and y0 in ("A", "B")
                v.append(ok)
                if ok:
                    f.append(x0 == y0)
        valid.append(float(tensor(v).mean()))
        freeflip.append(float(tensor(f).mean()) if f else float("nan"))
        natural.append(good)
    return dict(
        z=torch.stack(z),
        rec=torch.stack(rec),
        beh=torch.stack(behavior),
        check=torch.stack(checked),
        natural=tensor(natural, torch.bool),
        valid=tensor(valid),
        flip=tensor(freeflip),
    )


def gate(data):
    x = data["check"]
    b = data["beh"]
    orientation = ((x[:, :, 1] > 0.5).double() + (x[:, :, 0] < 0.5).double()).mean(1) / 2
    shift = (x[:, :, 1] - x[:, :, 0]).mean(1)
    rho = float(safe_corr(b[:, 0], b[:, 1]))
    flips = finite_mean(data["flip"])
    return dict(
        accuracy=boot(orientation),
        delta=boot(shift),
        choice_delta=boot(b.mean(1)),
        correlation=rho,
        valid=float(data["valid"].mean()),
        flips=flips,
        recognition_pass=float(orientation.mean()) >= 0.70 and float(shift.mean()) >= 0.10,
        behavior_reliable=float(data["valid"].mean()) >= 0.90
        and flips is not None
        and flips <= 0.15
        and rho >= 0.35,
    )


def fit(model):
    w = {}
    info = {}
    for d, dim in enumerate(DIMS):
        a = collect(model, range(4), d)
        b = collect(model, range(8, 10), d)
        fit = {}
        v = a["z"].mean((0, 1))
        w[f"rationale_{d}_v"] = v / v.norm().clamp_min(1e-14)
        for feat in ("z", "rec"):
            key = f"rationale_{d}_{feat}"
            x = a[feat].flip([1])
            reg, loss = cv(x, a["beh"])
            w[key] = fit_linear(x, a["beh"], reg)
            fit[feat] = dict(reg=reg, cv_loss=loss)
        info[dim] = dict(development=gate(a), validation=gate(b), predictors=fit)
    return w, info


def evaluate(model, w):
    v = read(OUT / "vocabulary.json")
    ix = [CORE.index(c) for c in CUES]
    out = {}
    for d, dim in enumerate(DIMS):
        a = collect(model, range(12, 20), d)
        valid = a["natural"]
        z = a["z"]
        y = a["beh"]
        transferred = w[f"{d}_direction"].reshape(len(CORE), len(v["targets"]) + 1)[ix].flatten()
        pp = [a[k].flip([1]) @ w[f"rationale_{d}_{k}"] for k in ("z", "rec")]
        gains = (y - pp[1]).square() - (y - pp[0]).square()
        out[dim] = dict(
            direct=gate(a),
            eligible=int(valid.sum()),
            rationale_direction=boot(pair_acc(z @ w[f"rationale_{d}_v"]).mean(1)[valid]),
            shorter_to_longer=boot(pair_acc(z @ transferred).mean(1)[valid]),
            behavior_over_recency=boot(gains.mean(1)[valid]),
            behavior_over_zero=boot((y.square() - (y - pp[0]).square()).mean(1)[valid]),
        )
    return out
