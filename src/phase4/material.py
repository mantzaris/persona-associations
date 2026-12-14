"""Two blind local writers work independently from observations, before subject acquisition."""

import re
import time
from .common import *
from phase3.generation import Subject
from phase3.material import messages

STYLES = (
    ("a curious visitor talking with a guide", "two friends comparing what they noticed"),
    ("a short audio documentary interview", "a practical conversation between a newcomer and a regular"),
    ("a working diary told in conversation", "a radio host asking a person on location"),
    ("an informal chat at the end of the day", "someone leading a very short demonstration"),
    ("a child asking an interested adult", "a reporter calling a witness"),
    ("a question from a class on a field trip", "two colleagues sorting out a detail"),
)


def parse(s):
    s = s.strip().replace("**", "").replace("“", '"').replace("”", '"')
    pair = re.search(
        r"(?:^|\n)\s*(?:Q(?:uestion)?|First speaker|Speaker 1)\s*:\s*(.*?)\s*(?:\n|\s)\s*(?:A(?:nswer)?|Second speaker|Speaker 2)\s*:\s*([^\n]+)",
        s,
        re.I | re.S,
    )
    if pair:
        q, a = (part.strip(' "\t') for part in pair.groups())
        if 2 <= len(q.split()) <= 34 and 2 <= len(a.split()) <= 38 and len(q) < 200 and len(a) < 220:
            return [q, a]
    return None


def author(args, device):
    model = args[0]
    r = ("qwen", "phi").index(model)
    source = read(DATA / "content_cards.json")
    out = DATA / f"author_{model}.json"
    if out.exists():
        return
    sub = Subject(model)
    items = []
    for i, f in enumerate(source):
        for side, topic in enumerate(f["domains"]):
            for c, card in enumerate(topic["cards"]):
                style = STYLES[(i + side + c // 2) % len(STYLES)][r]
                prompt = (
                    f"Write a brief standalone exchange for {style} about {topic['topic']}. "
                    f"The second speaker should convey this observation in fresh words: {card}. "
                    "The first speaker asks something specific. Avoid mentioning a previous conversation. "
                    "Give just two lines labelled Q: and A:. Each line must have at most 13 words."
                )
                items.append(dict(family=f["id"], side=side, card=c, style=style, prompt=prompt))
    start = time.monotonic()
    rows = []
    for j in range(0, len(items), 14):
        group = items[j : j + 14]
        outputs, _, _ = sub.decode([sub.prompt([], x["prompt"]) for x in group], 68)
        for item, generated in zip(group, outputs, strict=True):
            pair = parse(generated["text"])
            rows.append(
                dict(**item, raw=generated["text"], terminated=generated["terminated"], exchange=pair)
            )
        print(model, "writer", j + len(group), "/", len(items), flush=True)
    put(
        out,
        dict(
            model=model,
            revision=CFG["models"][model][1],
            decoding="greedy; writers had distinct style prompts and no access to the other version",
            device=device,
            seconds=time.monotonic() - start,
            rows=rows,
        ),
    )


def materials(args, device):
    cards = read(DATA / "content_cards.json")
    writers = [read(DATA / f"author_{m}.json") for m in ("qwen", "phi")]
    lookup = [{(x["family"], x["side"], x["card"]): x for x in v["rows"]} for v in writers]
    missing = []
    repaired = read(DATA / "writer_repairs.json") if (DATA / "writer_repairs.json").exists() else {}
    for i, f in enumerate(cards):
        f["versions"] = []
        for r, model in enumerate(("qwen", "phi")):
            sides = []
            for side, domain in enumerate(f["domains"]):
                turns = []
                for j, card in enumerate(domain["cards"]):
                    item = lookup[r][(f["id"], side, j)]
                    key = f"{f['id']}_{r}_{side}_{j}"
                    qa = item["exchange"]
                    provenance = dict(writer=model, card=j, style=item["style"])
                    if key in repaired:
                        qa = repaired[key]
                        provenance["repair"] = "edited transcription of local writer response"
                    if r == side == j == 0 and f["id"] in CFG["source_excerpts"]:
                        num, title, writer, q, a = CFG["source_excerpts"][f["id"]]
                        original = CACHE / "public_domain" / f"{num}.txt"
                        if original.exists():
                            assert file_hash(original) == CFG["source_hashes"][str(num)]
                            body = " ".join(original.read_text().replace("_", "").split())
                            assert q in body and a in body
                        qa = [q, a]
                        provenance = dict(
                            writer=writer,
                            title=title,
                            url=f"https://www.gutenberg.org/ebooks/{num}",
                            scope="two short excerpted speech fragments, with attribution and italics removed",
                            rights="public domain in the USA",
                            source_sha256=CFG["source_hashes"][str(num)],
                        )
                    if qa is None:
                        missing.append([key, item["raw"]])
                    turns.append(dict(qa=qa, provenance=provenance))
                sides.append(turns)
            f["versions"].append(sides)
        assert len(set(f["domains"][k]["topic"] for k in (0, 1))) == 2
    if missing:
        put(CACHE / "unparsed.json", missing)
        raise ValueError(f"{len(missing)} malformed local writer responses; see unparsed.json")
    assert all(
        len({tuple(z["qa"]) for v in f["versions"] for side in v for z in side}) == 12 for f in cards
    )
    put(DATA / "families.json", cards)
    print(
        "Prepared", len(cards), "families on immutable shared cards; four attributed literary excerpts"
    )
