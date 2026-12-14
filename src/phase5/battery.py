"""Development-only response menus and independently selected probe battery."""

import re
from phase4.engine import Reader
from .design import CFG, context
from .common import *


def pool_menus(m, device):
    sub = Reader(m, "fp32")
    f = read(DATA / "families.json")[0]
    _, hist, _, _, _, _ = context(sub, f, 0, "neutral", 8, 0, "standard")
    words = {}
    for c in CFG["pool"]:
        h = sub.prompt(hist, ORIGINAL["prompts"][0].format(c))
        logits = sub.forward([h])[0][0].double()
        options = []
        for token in logits.topk(160).indices.tolist():
            w = sub.tok.decode([token]).strip().lower()
            if w != c and re.fullmatch("[a-z]{2,16}", w) and w not in options:
                options.append(w)
            if len(options) == 4:
                break
        assert len(options) == 4
        words[c] = options
    put(
        OUT / f"battery/roots_{m}.json",
        dict(source="neutral development transcript P000", words=words, device=device),
    )


def build():
    roots = [read(OUT / f"battery/roots_{m}.json")["words"] for m in ("qwen", "phi")]
    out = {
        c: list(dict.fromkeys([v for pair in zip(*(rd[c] for rd in roots)) for v in pair]))
        for c in CFG["pool"]
    }
    put(OUT / "battery/menus.json", out)


def select():
    ids = CFG["pool"]
    stats = {}
    for m in ("qwen", "phi"):
        contrib = []
        avg = []
        for f in read(DATA / "families.json")[:8]:
            p = load_arrays(OUT / f"pool/{m}" / (f["id"] + ".npz"))["p"].unflatten(0, (2, 2))
            contrib.append(decomposition(p).sum(-1) * len(ids))
            avg.append(p.mean((0, 1)))
        mean = coarsen(torch.stack(avg).mean(0))
        entropy = -torch.special.xlogy(mean, mean).sum(-1)
        menu = read(OUT / "battery/menus.json")
        transfer = torch.stack(contrib).mean(0)
        stats[m] = dict(
            signed=transfer.tolist(),
            entropy=entropy.tolist(),
            coverage=(1 - mean[:, -1]).tolist(),
            menu=menu,
        )
    # Draw from four prespecified selection policies, round robin with duplicates removed.
    scores = tensor([stats[m]["signed"] for m in stats])
    entropy = tensor([stats[m]["entropy"] for m in stats])
    ranks = {m: scores[j].argsort(descending=True).tolist() for j, m in enumerate(("qwen", "phi"))}
    ranks["entropy"] = entropy.mean(0).argsort(descending=True).tolist()
    ranks["random"] = torch.randperm(len(ids), device=GPU, generator=rng(304)).tolist()
    take = list(dict.fromkeys(j for row in zip(*ranks.values()) for j in row))[:64]
    put(
        OUT / "battery/selection.json",
        dict(
            cues=[ids[j] for j in take],
            rankings={k: [ids[j] for j in ix] for k, ix in ranks.items()},
            development=stats,
            rule="interleaved Qwen/Phi mean signed margin, entropy and fixed random ranking",
        ),
    )


def run(args, device):
    if args == ["merge"]:
        build()
    elif args == ["select"]:
        select()
    else:
        pool_menus(args[0], device)
