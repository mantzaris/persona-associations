"""Prepare new disjoint topics and independently authored conversational realizations."""

import random
import re
from phase3.generation import Subject
from phase4.material import parse, STYLES
from .common import *

TASKS = (
    "a visible detail about the arrangement",
    "an action someone performs",
    "a specific difference someone notices",
)
WRITERS = ("qwen", "phi", "nemo")


def roster():
    bank = read(DATA / "topic_pool.json")
    g = random.Random(SEED)
    groups = []
    for category, items in bank.items():
        current = [(category, x) for x in items]
        g.shuffle(current)
        groups.append(current)
    pairs = []
    for group in groups:
        pairs.extend([(group.pop(), group.pop()) for _ in range(2)])
    for cycle in range(9):
        order = list(range(len(groups)))
        g.shuffle(order)
        for i in range(len(order)):
            pairs.append((groups[order[i]].pop(), groups[order[(i + 1) % len(order)]].pop()))
    g.shuffle(pairs)
    assert len({t for pair in pairs for _, t in pair}) == 352
    return [
        dict(
            id=f"P{i:03}",
            index=i,
            split="development" if i < 8 else "validation" if i < 16 else "evaluation",
            topics=[x[1] for x in pair],
            domains=[x[0] for x in pair],
        )
        for i, pair in enumerate(pairs)
    ]


def generate(sub, prompts, limit, batch):
    out = []
    for j in range(0, len(prompts), batch):
        group = prompts[j : j + batch]
        res, _, _ = sub.decode([sub.prompt([], x) for x in group], limit)
        out.extend(dict(text=z["text"], terminated=z["terminated"]) for z in res)
    return out


def cards(device):
    fs = roster()
    put(DATA / "roster.json", fs)
    m = Subject("qwen")
    items = [(f["id"], s, k, t) for f in fs for s, t in enumerate(f["topics"]) for k in range(3)]
    out = []
    for j in range(0, len(items), 36):
        path = CACHE / "cards" / f"{j}.json"
        if path.exists():
            out.extend(read(path))
            continue
        part = items[j : j + 36]
        prompts = [
            f"Imagine an ordinary, realistic scene involving {t}. Give one concrete English observation about {TASKS[k]} in this scene. Write one simple sentence of 6 to 12 words. No names, numbers, advice, lists or introductory text."
            for fid, s, k, t in part
        ]
        responses = generate(m, prompts, 38, 18)
        rows = []
        for (fid, s, k, t), raw in zip(part, responses):
            text = raw["text"].strip().split("\n")[0].strip(' -"')
            assert text and len(text) < 400, raw
            rows.append(dict(family=fid, side=s, card=k, topic=t, observation=text, raw=raw))
        out.extend(rows)
        put(path, rows)
    put(
        DATA / "cards.json",
        dict(author="qwen", revision=ORIGINAL["models"]["qwen"][1], instrument=TASKS, rows=out),
    )


def author(model, device):
    items = read(DATA / "cards.json")["rows"]
    sub = Subject(model)
    out = []
    r = WRITERS.index(model)
    # The third writer supplies both evaluator-disjoint secondary pairs on a fixed subset.
    if model == "nemo":
        items = [x for x in items if int(x["family"][1:]) < 40]
    for j in range(0, len(items), 32):
        path = CACHE / "writing" / model / f"{j}.json"
        if path.exists():
            out.extend(read(path))
            continue
        part = items[j : j + 32]
        rows = []
        for item in part:
            i = int(item["family"][1:])
            k = item["card"]
            s = item["side"]
            style = (
                STYLES[(i + s + k) % len(STYLES)][r % 2]
                if r < 2
                else "a conversational field notebook interview"
            )
            prompt = f"Write a standalone exchange about {item['topic']} for {style}. The reply conveys this observation in your own words: {item['observation']} Keep its facts. Write just two lines, Q: followed by a specific question, then A: followed by the short reply. At most 13 words each."
            rows.append(dict(family=item["family"], side=s, card=k, style=style, prompt=prompt))
        for row, res in zip(rows, generate(sub, [x["prompt"] for x in rows], 62, 16)):
            row.update(raw=res, qa=parse(res["text"]))
        failed = [x for x in rows if x["qa"] is None]
        if failed:
            for x, res in zip(
                failed,
                generate(
                    sub,
                    [
                        x["prompt"]
                        + " Format exactly as Q: ... on line one and A: ... on line two, without speaker names or markup."
                        for x in failed
                    ],
                    84,
                    8,
                ),
            ):
                x.update(retry=res, qa=parse(res["text"]))
                if not x["qa"]:
                    t = res["text"].replace("**", "").strip()
                    lines = [
                        re.sub(r"^.{0,18}?:\s*", "", l).strip(' "‘’“”')
                        for l in t.splitlines()
                        if l.strip()
                    ]
                    if (
                        len(lines) >= 2
                        and "?" in lines[0]
                        and len(lines[0]) < 240
                        and len(lines[1]) < 300
                    ):
                        x["qa"] = lines[:2]
                        x["parse_repair"] = True
        out.extend(rows)
        put(path, rows)
        print(model, j + len(rows), len(items), flush=True)
    put(
        DATA / f"writer_{model}.json",
        dict(model=model, revision=ORIGINAL["models"][model][1], device=device, rows=out),
    )


def assemble(device):
    fs = read(DATA / "roster.json")
    writers = {}
    edits = {
        m: read(DATA / f"editorial_{m}.json") if (DATA / f"editorial_{m}.json").is_file() else {}
        for m in WRITERS
    }
    for m in WRITERS:
        rows = read(DATA / f"writer_{m}.json")["rows"]
        writers[m] = {(x["family"], x["side"], x["card"]): x for x in rows}
    missing = []
    for f in fs:
        f["versions"] = []
        for m in WRITERS[: 3 if f["index"] < 40 else 2]:
            sides = []
            for s in (0, 1):
                block = []
                for k in range(3):
                    x = writers[m][f["id"], s, k]
                    qa = edits[m].get(f"{f['id']}/{s}/{k}", x)["qa"]
                    if not qa:
                        missing.append([m, f["id"], s, k, x.get("retry", x["raw"])])
                    block.append(dict(qa=qa, writer=m, card=k))
                sides.append(block)
            f["versions"].append(sides)
    if missing:
        put(CACHE / "unparsed.json", missing)
        raise ValueError(f"{len(missing)} writer outputs need transcription")
    put(DATA / "families.json", fs)


def run(args, device):
    if args == ["cards"]:
        cards(device)
    elif args == ["assemble"]:
        assemble(device)
    else:
        author(args[0], device)
