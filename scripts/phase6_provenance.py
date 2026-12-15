"""Check new labels, pairs and complete topical exchanges against all archived phases."""

import hashlib
import json
from pathlib import Path
import re
import unicodedata

root = Path(__file__).resolve().parents[1]
out = root / "results/ada_associations_v6"
out.mkdir(parents=True, exist_ok=True)


def norm(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


hashes = {}
old = set()
pairs = set()
dialogue = set()


def read(p):
    b = (root / p).read_bytes()
    hashes[p] = hashlib.sha256(b).hexdigest()
    return json.loads(b) if p.endswith(".json") else b.decode()


def add(a):
    z = tuple(sorted(norm(t) for t in a))
    old.update(z)
    if len(z) == 2:
        pairs.add(z)


def visit(o):
    if isinstance(o, dict):
        if isinstance(o.get("qa"), list) and len(o["qa"]) == 2:
            yield tuple(map(norm, o["qa"]))
        for x in o.values():
            yield from visit(x)
    if isinstance(o, list):
        for a, b in zip(o, o[1:]):
            if (
                isinstance(a, dict)
                and isinstance(b, dict)
                and a.get("role") == "user"
                and b.get("role") == "assistant"
            ):
                yield norm(a["content"]), norm(b["content"])
        for x in o:
            yield from visit(x)


for name in ("topics", "additional_topics", "reserved_topics"):
    for line in read("data/stimuli/" + name + ".txt").splitlines():
        if line.startswith("#"):
            continue
        p = line.split("|")
        if len(p) >= 4:
            add((p[0], p[2]))
        elif len(p) == 2:
            add(p)
for name in ("materials", "screened_materials"):
    for f in read("results/ada_associations_v1/" + name + ".json"):
        add(f["topics"])
        dialogue.update(visit(f["versions"]))
for f in read("results/ada_associations_v2/materials.json"):
    add([f["setting"]])
    dialogue.update(visit(f["versions"]))
for f in read("results/ada_associations_v3/family_registry.json"):
    add([f["topic"]])
    dialogue.update(visit(f["histories"]))
for ver in (4, 5):
    for f in read(f"data/phase{ver}/families.json"):
        add(f["topics"] if ver == 5 else [x["topic"] for x in f["domains"]])
        dialogue.update(visit(f["versions"]))
seen = set()
owners = {}
summary = {}
for f in read("data/phase6/families.json"):
    labels = tuple(sorted(map(norm, f["topics"])))
    assert not (set(labels) & (seen | old)) and labels not in pairs, (f["id"], labels)
    seen.update(labels)
    record = summary.setdefault(
        f["split"],
        dict(families=0, exchanges=0, within_family_duplicates=0, mechanical_transcriptions=0),
    )
    record["families"] += 1
    record["mechanical_transcriptions"] += sum(
        x["format_fallback"] for v in f["versions"] for b in v for x in b
    )
    for qa in visit(f["versions"]):
        assert qa not in dialogue, (f["id"], qa)
        record["within_family_duplicates"] += int(qa in owners)
        assert owners.setdefault(qa, f["id"]) == f["id"], (f["id"], qa)
        record["exchanges"] += 1
p = out / "provenance.json"
p.write_text(
    json.dumps(
        dict(
            hashes=hashes,
            old_topics=len(old),
            old_pairs=len(pairs),
            old_exchanges=len(dialogue),
            new_topics=len(seen),
            splits=summary,
        ),
        indent=2,
    )
    + "\n"
)
print(summary)
