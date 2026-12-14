"""Privileged lexical, semantic, adjacency and position predictors built without association outcomes."""

import re
from pathlib import Path
from transformers import AutoModel, AutoTokenizer
from phase4.design import original
from .design import CFG, ALL, order
from .common import *


def run(args, device):
    rev = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
    path = (
        Path.home()
        / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots"
        / rev
    )
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    enc = AutoModel.from_pretrained(path, local_files_only=True, device_map={"": "cuda:0"}).eval()
    fs = read(DATA / "families.json")
    cs = CORE + CFG["pool"]
    texts = sorted(
        set(
            [" ".join(q) for f in fs for r in range(len(f["versions"])) for q in original(f, r)]
            + cs
            + [t for f in fs for t in f["topics"]]
        )
    )
    idx = {x: j for j, x in enumerate(texts)}
    emb = []
    for j in range(0, len(texts), 64):
        batch = tok(
            texts[j : j + 64], padding=True, truncation=True, max_length=180, return_tensors="pt"
        ).to(GPU)
        vec = enc(**batch).last_hidden_state
        emb.append(
            torch.nn.functional.normalize(
                (vec * batch.attention_mask[:, :, None]).sum(1) / batch.attention_mask.sum(1)[:, None],
                dim=1,
            )
        )
    em = torch.cat(emb).double()
    e = em[[idx[c] for c in cs]]
    fixed = torch.randn(384, 12, device=GPU, dtype=torch.double, generator=rng(167)) / 384**0.5
    weights = tensor([2 ** (-(5 - j) / 3) for j in range(6)])
    weights /= weights.sum()
    rows = []
    dist = []
    overlap = []
    vectors = {}
    term_meta = []
    for f in fs:
        versions = []
        for r in range(len(f["versions"])):
            sentences = [" ".join(pair) for pair in original(f, r)]
            words = [re.findall(r"[a-z]+", x.lower()) for x in sentences]
            sem = em[[idx[x] for x in sentences]]
            bows = torch.stack(
                [
                    torch.bincount(
                        tensor([int(digest(w)[:8], 16) % 64 for w in ws], torch.long), minlength=64
                    ).double()
                    for ws in words
                ]
            )
            lengths = tensor([len(tok.encode(x, add_special_tokens=False)) for x in sentences])
            sim = sem @ sem.T
            versions.append(sem)
            vocab = set(w for ws in words for w in ws)
            term_meta.append(
                dict(
                    family=f["id"], r=r, overlap=[c for c in cs if c in vocab], lengths=lengths.tolist()
                )
            )
            for arm in ALL:
                ix = order(f, arm)
                s = sem[ix]
                bow = bows[ix]
                feats = dict(
                    bag=bow.sum(0),
                    recent=bow[-1],
                    lexical=weights @ bow,
                    semantic=weights @ s,
                    semantic_mean=s.mean(0),
                    position=lengths[ix],
                    adjacency=sim[ix[:-1], ix[1:]],
                    topic_transitions=tensor([int((a // 3) != (b // 3)) for a, b in zip(ix, ix[1:])]),
                )
                feats["predictor"] = torch.cat(
                    [
                        feats["lexical"] / 8,
                        feats["semantic"] @ fixed,
                        feats["position"] / 32,
                        feats["adjacency"],
                        feats["topic_transitions"],
                    ]
                )
                for k, v in feats.items():
                    vectors.setdefault(k, []).append(v)
                rows.append([f["id"], r, arm])
        dist.append(torch.cat(versions) @ e.T)
    # Maximum similarity to any utterance conservatively identifies relatively distant cues.
    checkpoint(
        OUT / "text/features.npz",
        **{k: torch.stack(v) for k, v in vectors.items()},
        cue_similarity=torch.stack([d.amax(0) for d in dist]),
        topic_similarity=torch.stack([em[idx[f["topics"][0]]] @ em[idx[f["topics"][1]]] for f in fs]),
    )
    put(
        OUT / "text/features.json",
        dict(
            rows=rows,
            cues=cs,
            terms=term_meta,
            model=rev,
            method="mean pooled MiniLM; length and order features use the six topical utterances; shared bookend and suffix fixed",
            device=device,
        ),
    )
