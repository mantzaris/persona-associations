"""Outcome-blind semantic distance for the earlier families and independent case audits."""

import gzip
import csv
from pathlib import Path
from transformers import AutoModel, AutoTokenizer
from phase4.design import original
from .common import *


def run(args, device):
    fs = [f for f in read(ROOT / "data/phase4/families.json") if f["split"] == "evaluation"]
    rev = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
    path = (
        Path.home()
        / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots"
        / rev
    )
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    enc = AutoModel.from_pretrained(path, local_files_only=True, device_map={"": "cuda:0"}).eval()
    texts = CORE + [" ".join(q) for f in fs for r in (0, 1) for q in original(f, r)]
    vectors = []
    for j in range(0, len(texts), 32):
        batch = tok(texts[j : j + 32], padding=True, return_tensors="pt").to(GPU)
        v = enc(**batch).last_hidden_state
        vectors.append(
            torch.nn.functional.normalize(
                (v * batch.attention_mask[:, :, None]).sum(1) / batch.attention_mask.sum(1)[:, None],
                dim=-1,
            )
        )
    z = torch.cat(vectors).double()
    sim = (z[len(CORE) :] @ z[: len(CORE)].T).reshape(len(fs), 12, len(CORE)).amax(1)
    with gzip.open(OUT / "discovery/edges.csv.gz", "rt") as stream:
        edges = list(csv.DictReader(stream))
    source = {(x["model"], x["family"]): x for x in read_rows(PREV / "family_estimates.csv")}
    rows = []
    for g in read_rows(OUT / "discovery/families.csv"):
        i = next(i for i, f in enumerate(fs) if f["id"] == g["family"])
        e = [x for x in edges if x["model"] == g["model"] and x["family"] == g["family"]]
        c = tensor([float(next(x for x in e if x["cue"] == w)["cue_contribution"]) for w in CORE])
        old = source[g["model"], g["family"]]
        far = sim[i].argsort()[:3]
        close = sim[i].argsort()[-3:]
        rows.append(
            dict(
                model=g["model"],
                family=g["family"],
                natural=g["natural"],
                margin=g["margin"],
                distance_cue_contribution_corr=float(corr(sim[i], c.abs())),
                far_three_margin=float(c[far].sum() * 2),
                near_three_margin=float(c[close].sum() * 2),
                far_cues=" ".join(CORE[j] for j in far),
                nearest=CORE[int(sim[i].argmax())],
                lexical_recency_margin=old["text_lex_decay_margin"],
                semantic_recency_margin=old["text_sem_decay_margin"],
                anchor_direction_cosine=old["alternate_anchor_cosine"],
                prompt_direction_cosine=old["alternate_probe_cosine"],
            )
        )
    write_rows(OUT / "discovery/context.csv", rows)
