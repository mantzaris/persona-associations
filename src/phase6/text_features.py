"""Independent semantic coordinates and fixed privileged text features; no evaluation laws."""

import re
from pathlib import Path
from transformers import AutoModel, AutoTokenizer
from phase4.design import original, slots
from persona_associations.device import gpu_tree
from .assay import pool
from .common import *

REV = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"


def run(args, device):
    fs = read(DATA / "families.json")
    words = read(OUT / "instrument.json")["cues"]
    old = [t for f in read(ROOT / "data/phase5/families.json") for t in f["topics"]]
    old.extend(x["topic"] for f in read(ROOT / "data/phase4/families.json") for x in f["domains"])
    old = list(dict.fromkeys(old))
    pairs = [[(" ".join(e)) for e in original(f, r)] for f in fs for r in (0, 1)]
    texts = list(
        dict.fromkeys(
            words + old + [t for f in fs for t in f["topics"]] + [v for row in pairs for v in row]
        )
    )
    ix = {t: i for i, t in enumerate(texts)}
    path = (
        Path.home()
        / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots"
        / REV
    )
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    enc = AutoModel.from_pretrained(path, local_files_only=True, device_map={"": "cuda:0"}).eval()
    gpu_tree([*enc.parameters(), *enc.buffers()])
    em = []
    for j in range(0, len(texts), 64):
        z = tok(
            texts[j : j + 64], padding=True, truncation=True, max_length=160, return_tensors="pt"
        ).to(GPU)
        h = enc(**z).last_hidden_state
        em.append(
            torch.nn.functional.normalize(
                (h * z.attention_mask[:, :, None]).sum(1) / z.attention_mask.sum(1, keepdim=True),
                dim=-1,
            )
        )
    em = torch.cat(em).double()
    e = em[[ix[t] for t in words]]
    prev = em[[ix[t] for t in old]]
    proj = torch.randn(384, 32, device=GPU, dtype=torch.double, generator=generator(89)) / 384**0.5
    weights = 2 ** (-torch.arange(5, -1, -1, device=GPU, dtype=torch.double) / 2)
    weights /= weights.sum()
    features = []
    literal = []
    similarities = []
    nearest = []
    for i, f in enumerate(fs):
        topic = em[[ix[t] for t in f["topics"]]]
        best = (topic @ prev.T).max(1)
        nearest.append(
            dict(
                family=f["id"],
                prior=[old[j] for j in best.indices.tolist()],
                cosine=best.values.tolist(),
            )
        )
        similarities.append((topic @ e.T).max(0).values)
        full = set()
        dirs = []
        for r in (0, 1):
            turns = pairs[2 * i + r]
            full.update(re.findall(r"[a-z]+", " ".join(turns).lower()))
            x = em[[ix[t] for t in turns]]
            counts = tensor(
                [[re.findall(r"[a-z]+", t.lower()).count(w) for w in words] for t in turns]
            )
            tokens = tensor([len(tok.encode(t, add_special_tokens=False)) for t in turns])
            vals = []
            for arm in ("AB", "BA"):
                ids = slots(f["index"], arm)
                v = x[ids]
                vals.append(
                    torch.cat(
                        (
                            weights @ (v @ proj),
                            weights @ counts[ids],
                            tokens[ids] / 30,
                            (v[:-1] * v[1:]).sum(-1),
                            weights @ (v @ e.T),
                        )
                    )
                )
            dirs.append(vals[0] - vals[1])
        features.append(torch.stack(dirs))
        literal.append([w in full for w in words])
    checkpoint(
        OUT / "features" / "text.npz",
        emb=e,
        recency=torch.stack(features),
        literal=tensor(literal, torch.bool),
        similarity=torch.stack(similarities),
    )
    put(
        OUT / "features" / "text.json",
        dict(
            revision=REV,
            device=device,
            words=words,
            families=[f["id"] for f in fs],
            prior_semantic_nearest=nearest,
            scope="Nearest cosine is descriptive; shared instruments and ordinary themes may recur.",
        ),
    )
