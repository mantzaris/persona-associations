"""Lexical and semantic predictors see text alone, including the same removed-order controls."""

import re
from transformers import AutoModel, AutoTokenizer
from .common import *
from .design import turns, PRIMARY


def features(args, device):
    revision = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
    path = (
        Path.home()
        / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots"
        / revision
    )
    encoder = AutoModel.from_pretrained(path, local_files_only=True, device_map={"": "cuda:0"}).eval()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)

    def embed(texts):
        result = []
        for start in range(0, len(texts), 32):
            batch = tok(
                texts[start : start + 32],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(GPU)
            hidden = encoder(**batch).last_hidden_state
            result.append(
                torch.nn.functional.normalize(
                    (hidden * batch.attention_mask[:, :, None]).sum(1)
                    / batch.attention_mask.sum(1)[:, None],
                    dim=1,
                )
            )
        return torch.cat(result)

    items = []
    all_turns = set()
    for f in read(DATA / "families.json"):
        for r in (0, 1):
            for arm in PRIMARY:
                ex = [" ".join(t) for t in turns(f, r, arm, 8)]
                items.append((f["id"], r, arm, ex))
                all_turns.update(ex)
    ordered = sorted(all_turns)
    index = {w: i for i, w in enumerate(ordered)}
    sentences = embed(ordered)
    full = embed([" ".join(ex) for _, _, _, ex in items])
    vectors = {k: [] for k in ("bag", "recent", "sem_decay", "sem_mean", "full", "lex_decay")}
    for j, (fid, r, arm, ex) in enumerate(items):
        words = [re.findall(r"[a-z0-9]+", t.lower()) for t in ex]
        bins = [tensor([seed("term " + w) % 128 for w in ws], torch.long) for ws in words]
        bow = torch.stack([torch.bincount(z, minlength=128) for z in bins]).double()
        order = torch.arange(len(ex) - 1, -1, -1, device=GPU, dtype=torch.double)
        weight = 2 ** (-order / 3.0)
        weight = weight / weight.sum()
        semantic = sentences[[index[t] for t in ex]].double()
        for k, v in dict(
            bag=bow.sum(0),
            recent=bow[-4:].sum(0),
            lex_decay=weight @ bow,
            sem_decay=weight @ semantic,
            sem_mean=semantic.mean(0),
            full=full[j].double(),
        ).items():
            vectors[k].append(v)
    checkpoint(OUT / "history_features.npz", **{k: torch.stack(v) for k, v in vectors.items()})
    put(
        OUT / "history_features.json",
        dict(
            ids=[[i, r, a] for i, r, a, _ in items],
            model="sentence-transformers/all-MiniLM-L6-v2",
            revision=revision,
            full_token_limit=512,
            full_untruncated_tokens=[len(tok.encode(" ".join(ex))) for _, _, _, ex in items],
            lexical_bins=128,
            recency_half_life=3,
        ),
    )
    print("frozen history-only features", len(items), len(ordered))
