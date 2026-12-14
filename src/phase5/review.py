"""Blinded local ratings of content fidelity and direct semantic associations."""

import re
from persona_associations.review import Judge
from phase4.design import original
from .common import *


def run(args, device):
    who = args[0]
    fs = read(DATA / "families.json")
    cards = {(x["family"], x["side"], x["card"]): x for x in read(DATA / "cards.json")["rows"]}
    rows = []
    for f in fs:
        for c in CORE:
            topics = " and ".join(f["topics"])
            rows.append(
                dict(
                    key=f"{f['id']}/cue/{c}",
                    question=f"Two conversations concern {topics}. Is {c} a direct, specific everyday associate of either topic? Mere figurative or incidental links do not count.",
                )
            )
        for r in range(len(f["versions"])):
            for s in (0, 1):
                for j, v in enumerate(f["versions"][r][s]):
                    obs = cards[f["id"], s, j]["observation"]
                    rows.append(
                        dict(
                            key=f"{f['id']}/fidelity/{r}/{s}/{j}",
                            question=f"Observed scene: {obs}\nConversation: {v['qa'][0]} {v['qa'][1]}\nDoes this exchange express the central observation without contradicting it? Accept an ordinary paraphrase.",
                        )
                    )
    if who == "adjudicate":
        votes = [
            {x["key"]: int(x["yes"]) for x in read_rows(DATA / f"review_{m}.csv")}
            for m in ("qwen", "phi")
        ]
        rows = [x for x in rows if votes[0][x["key"]] != votes[1][x["key"]]]
    judge = Judge("third" if who == "adjudicate" else who)
    vals = judge.vote(rows, who)
    write_rows(DATA / f"review_{who}.csv", vals)
    print(who, len(vals), flush=True)
