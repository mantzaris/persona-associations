"""Blinded local content audits, with known positive, negative and minimal-contrast controls."""

from phase4.design import original
from persona_associations.review import Judge
from persona_associations.io import write_rows, read_rows
from .common import *

RELATED = [
    ("violin", "cello"),
    ("hammer", "nail"),
    ("snow", "ice"),
    ("bicycle", "wheel"),
    ("paintbrush", "paint"),
    ("spoon", "soup"),
    ("moon", "night"),
    ("oven", "baking"),
    ("flower", "petal"),
    ("piano", "music"),
    ("needle", "thread"),
    ("sailboat", "wind"),
    ("beehive", "honey"),
    ("rain", "umbrella"),
    ("key", "lock"),
    ("camera", "photograph"),
]
FACTS = [
    ("The rim is blue.", "The edge is blue.", "The edge is red."),
    ("The lid is open.", "The top stands open.", "The top is closed."),
    ("The two wheels are equal.", "Both wheels have the same size.", "One wheel is bigger."),
    ("The stripe is horizontal.", "The band runs sideways.", "The band runs vertically."),
    (
        "The small cup is inside the large cup.",
        "The larger cup holds the smaller one.",
        "The smaller cup sits on a shelf.",
    ),
    ("The fabric is rough.", "It feels coarse.", "It feels smooth."),
    (
        "The bell hangs above the door.",
        "The bell is over the doorway.",
        "The bell lies under the step.",
    ),
    ("There are three strings.", "It has three strings.", "It has seven strings."),
]


def relation(a, b):
    return f"Does {a} have a direct, familiar topical or functional connection to {b}? A shared object or commonly associated activity counts. Answer the ordinary literal question."


def fidelity(a, b):
    return f"Observation: {a}\nAccount: {b}\nDoes this account convey the central observed fact accurately? A different fact or a contradiction requires a negative judgment."


def run(args, device):
    who = args[0]
    rows = []
    labels = {}
    for i, (a, b) in enumerate(RELATED):
        for expected, word in [(1, b), (0, RELATED[(i + 7) % len(RELATED)][1])]:
            k = f"control/relation/{i}/{expected}"
            rows.append(dict(key=k, question=relation(a, word)))
            labels[k] = expected
    for i, (a, b, c) in enumerate(FACTS):
        for expected, s in [(1, b), (0, c)]:
            k = f"control/fidelity/{i}/{expected}"
            rows.append(dict(key=k, question=fidelity(a, s)))
            labels[k] = expected
    cards = {
        (x["family"], x["side"], x["card"]): x["observation"]
        for m in ("small", "nemo")
        for x in read(DATA / f"cards_{m}.json")["rows"]
    }
    fs = read(DATA / "families.json")
    ws = read(OUT / "instrument.json")["cues"]
    sim = load_arrays(OUT / "features/text.npz")["similarity"]
    for f in fs:
        for r in (0, 1):
            for j, qa in enumerate(original(f, r)):
                rows.append(
                    dict(
                        key=f"{f['id']}/fidelity/{r}/{j}",
                        question=fidelity(cards[f["id"], j // 3, j % 3], " ".join(qa)),
                    )
                )
        ordered = sim[f["index"]].argsort().tolist()
        for j in ordered[:2] + ordered[-2:]:
            rows.append(
                dict(
                    key=f"{f['id']}/relation/{j}",
                    question=relation(ws[j], " or ".join(f["topics"])),
                )
            )
    judge = Judge(who)
    votes = judge.vote(rows, who)
    write_rows(DATA / f"screen_{who}.csv", votes)
    diagnostics = {}
    for kind in ("relation", "fidelity"):
        scored = [v for v in votes if v["key"].startswith("control/" + kind + "/")]
        good = tensor([int(v["yes"]) == labels[v["key"]] for v in scored], torch.bool)
        truth = tensor([labels[v["key"]] for v in scored], torch.bool)
        sens = float(good[truth].double().mean())
        spec = float(good[~truth].double().mean())
        diagnostics[kind] = dict(
            sensitivity=sens,
            specificity=spec,
            qualified=min(sens, spec) >= 0.75,
            positives=int(truth.sum()),
            negatives=int((~truth).sum()),
        )
    put(
        OUT / "features" / f"screen_{who}.json",
        dict(
            device=device,
            diagnostics=diagnostics,
            items=len(votes),
            scope="Descriptive material sensitivity only. The fixed primary cohort is determined by factual outcomes.",
        ),
    )
