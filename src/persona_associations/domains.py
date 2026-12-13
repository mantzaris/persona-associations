"""Outcome-blind subject categories and leave-one-subject-out dependence sensitivity."""
from collections import defaultdict
import json
import time

import torch

from .io import atomic_json, read_rows, write_rows
from .review import Judge

SUBJECTS = (
    "living organisms and ecology", "earth, oceans and climate", "physics and astronomy",
    "engineering and manufacturing", "computing and mathematics", "history and archaeology",
    "language, art and cultural practice", "civic life, trade and administration",
)


def classify(out):
    started = time.perf_counter()
    pairs = json.loads((out / "screened_materials.json").read_text())
    reviewer = Judge("phi")
    topics = sorted({topic for pair in pairs for topic in pair["topics"]})
    scores = defaultdict(list)
    letters = "ABCDEFGH"
    tokens = [sorted({ids[0] for form in (c, " " + c)
                      if len(ids := reviewer.tok.encode(form, add_special_tokens=False)) == 1}) for c in letters]
    if not all(tokens):
        raise RuntimeError("Subject classification requires a token for every option")
    for order in (list(range(len(SUBJECTS))), list(reversed(range(len(SUBJECTS))))):
        choices = "\n".join(f"{c}. {SUBJECTS[i]}" for c, i in zip(letters, order))
        for offset in range(0, len(topics), 12):
            group = topics[offset:offset+12]
            prompts = []
            for title in group:
                message = f"Choose the best library subject for the title '{title}'.\n{choices}\nReturn its letter."
                prompts.append(reviewer.tok.apply_chat_template([{"role":"user","content":message}],
                    tokenize=False, add_generation_prompt=True))
            inputs = reviewer.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
            logits = reviewer.net(**inputs, logits_to_keep=1, use_cache=False).logits[:,-1].float()
            probabilities = torch.stack([logits[:, ids].logsumexp(-1) for ids in tokens], 1).softmax(1)
            for title, values in zip(group, probabilities[:, sorted(range(len(order)),key=order.__getitem__) ]):
                scores[title].append(values)
    rows = []
    for title in topics:
        votes = torch.stack(scores[title])
        prob, k = votes.mean(0).max(0)
        rows.append(dict(topic=title, subject=SUBJECTS[int(k)], probability=float(prob),
                         order_agreement=bool(votes.argmax(1).unique().numel()==1)))
    write_rows(out/"topic_subjects.csv", rows)
    atomic_json(out/"domain_receipt.json", dict(seconds=time.perf_counter()-started, titles=len(rows),
        peak_mib=torch.cuda.max_memory_allocated()/2**20, method="Phi-4-mini, averaged forward and reversed letter lists; titles only."))


def sensitivity(out,tables):
    from .analysis import grouped
    pairs = json.loads((out/"screened_materials.json").read_text())
    subjects = {r["topic"]:r["subject"] for r in read_rows(out/"topic_subjects.csv")}
    membership = {p["pair"]:{subjects[t] for t in p["topics"]} for p in pairs}
    rows = []
    for population in ("natural", "supplied"):
        blocks = [r for r in tables["pair_effects"] if r["stage"]=="evaluate" and r["screen"] and r["population"]==population]
        for metric in ("T","B","geometry_rho"):
            effects=grouped(blocks, metric, 2)
            for subject in SUBJECTS:
                kept = [value for pair,value in effects.items() if subject not in membership[pair]]
                rows.append(dict(population=population,metric=metric,omitted_subject=subject,
                    removed=len(effects)-len(kept),retained=len(kept),mean=sum(kept)/len(kept) if kept else None))
    write_rows(out/"domain_sensitivity.csv",rows)
