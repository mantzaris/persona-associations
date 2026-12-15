"""Two source authors and two separate, blinded rewrite authors on the local GPU."""

import re
from phase3.generation import Subject
from phase4.material import parse, STYLES
from persona_associations.model import Reader as SmallAuthor
from .common import *

SOURCE = ("nemo", "small")
WRITERS = ("qwen", "phi")
DETAIL = (
    "its shape or arrangement",
    "a person interacting with it",
    "one distinctive visible feature",
)


def roster():
    groups = read(DATA / "topic_inventory.json")
    gen = generator()
    queues = [
        [v[i] for i in torch.randperm(len(v), generator=gen, device=GPU).tolist()]
        for v in groups.values()
    ]
    names = list(groups)
    pairs = []
    for cycle in range(12):
        ix = torch.randperm(len(names), generator=gen, device=GPU).tolist()
        for pos, i in enumerate(ix):
            j = i if cycle < 2 else ix[(pos + 1) % len(ix)]
            pairs.append([(names[i], queues[i].pop()), (names[j], queues[j].pop())])
    assert all(not q for q in queues)
    order = torch.randperm(len(pairs), generator=gen, device=GPU).tolist()
    rows = []
    for i, j in enumerate(order):
        pair = pairs[j]
        rows.append(
            dict(
                id=f"N{i:03}",
                index=i,
                split="development" if i < 16 else "validation" if i < 32 else "evaluation",
                topics=[x[1] for x in pair],
                domains=[x[0] for x in pair],
                source=SOURCE[(i // 2 + i % 2) % 2],
            )
        )
    assert len(rows) == 192 and len({t.casefold() for f in rows for t in f["topics"]}) == 384
    put(DATA / "roster.json", rows)


def decode(sub, prompts, limit):
    ids = [sub.format([dict(role="user", content=p)], True) for p in prompts]
    answers, _, _ = sub.decode(ids, limit)
    return [dict(text=x["text"], terminated=x["terminated"]) for x in answers]


def clean(s):
    return s.strip().split("\n")[0].strip(' "\t-*')


def format_qa(s):
    qa = parse(s)
    if qa:
        return qa
    lines = [
        re.sub(r"^(?:\*{0,2})?(?:question|answer|Q|A)\s*[:.)-]\s*", "", q, flags=re.I).strip(' *"')
        for q in s.splitlines()
        if q.strip()
    ]
    if len(lines) >= 2 and "?" in lines[0] and 2 <= len(lines[1].split()) <= 38:
        return lines[:2]
    return None


def produce(who, is_source, device):
    fs = read(DATA / "roster.json")
    sub = SmallAuthor("1.5B") if who == "small" else Subject(who)
    if is_source:
        items = [
            dict(family=f["id"], side=s, card=k, topic=topic)
            for f in fs
            if f["source"] == who
            for s, topic in enumerate(f["topics"])
            for k in range(3)
        ]
    else:
        items = sorted(
            [x for author in SOURCE for x in read(DATA / f"cards_{author}.json")["rows"]],
            key=lambda x: (x["family"], x["side"], x["card"]),
        )
        items = [
            {k: x[k] for k in ("family", "side", "card", "topic", "observation")} for x in items
        ]
    lane = "cards" if is_source else "writer"
    all_rows = []
    for j in range(0, len(items), 16):
        path = CACHE / "material" / (lane + "_" + who) / f"{j:04}.json"
        part = items[j : j + 16]
        if path.exists():
            done = read(path)
            assert [x["family"] for x in done] == [x["family"] for x in part]
            all_rows.extend(done)
            continue
        for x in part:
            if is_source:
                x["prompt"] = (
                    f"Describe an ordinary scene featuring {x['topic']}. Write one short English sentence about {DETAIL[x['card']]}. State a single concrete observation someone could see. Avoid names, numbers, lists and introductions."
                )
            else:
                style = STYLES[(int(x["family"][1:]) + x["card"] + x["side"]) % len(STYLES)][
                    WRITERS.index(who)
                ]
                x["prompt"] = (
                    f"Write a standalone exchange for {style} about {x['topic']}. Express this factual observation in fresh words: {x['observation']} Keep the concrete fact. Write only two short lines, Q: a specific question and A: its answer. Use English, at most thirteen words per line."
                )
        answers = decode(sub, [x["prompt"] for x in part], 48 if is_source else 64)
        for x, answer in zip(part, answers):
            x["raw"] = answer
            if is_source:
                x["observation"] = clean(answer["text"])
                assert x["observation"]
            else:
                x["qa"] = format_qa(answer["text"])
        if not is_source:
            missing = [x for x in part if not x["qa"]]
            if missing:
                retry = decode(
                    sub,
                    [
                        x["prompt"]
                        + "\nExample format:\nQ: What stands out?\nA: A particular visible feature.\nNow give your own two lines."
                        for x in missing
                    ],
                    90,
                )
                for x, a in zip(missing, retry):
                    x["retry"] = a
                    x["qa"] = format_qa(a["text"])
        put(path, part)
        all_rows.extend(part)
        if j % 128 == 0:
            print(lane, who, j, flush=True)
    put(
        DATA / f"{lane}_{who}.json",
        dict(author=who, precision="bf16", device=device, rows=all_rows),
    )


def assemble():
    fs = read(DATA / "roster.json")
    writers = {}
    for who in WRITERS:
        writers[who] = {
            (x["family"], x["side"], x["card"]): x
            for x in read(DATA / f"writer_{who}.json")["rows"]
        }
    for f in fs:
        versions = []
        for who in WRITERS:
            sides = []
            for s in range(2):
                turns = []
                for c in range(3):
                    row = writers[who][f["id"], s, c]
                    qa = row["qa"]
                    if qa is None:
                        # A deterministic, auditable transcription of the author's intact answer.
                        m = re.search(
                            r"(?:A(?:nswer)?\s*[:.)-])\s*(.+)",
                            row.get("retry", row["raw"])["text"],
                            re.I,
                        )
                        qa = [
                            f"What detail did you notice about {row['topic']}?",
                            clean(m[1]) if m else row["observation"],
                        ]
                    turns.append(dict(qa=qa, writer=who, format_fallback=row["qa"] is None))
                sides.append(turns)
            versions.append(sides)
        f["versions"] = versions
    put(DATA / "families.json", fs)


def run(args, device):
    if args == ["roster"]:
        roster()
    elif args == ["assemble"]:
        assemble()
    else:
        produce(args[1], args[0] == "cards", device)
