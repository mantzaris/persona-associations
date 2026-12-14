"""Compare released topic labels and paired topical utterances against all four earlier archives."""

import hashlib
import json
from pathlib import Path
import re
import unicodedata

root = Path(__file__).resolve().parents[1]
out = root / "results/ada_associations_v5"
topics, pairs, prior_exchanges = set(), set(), set()
sources = {}


def norm(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def read(rel):
    src = root / rel
    b = src.read_bytes()
    sources[rel] = hashlib.sha256(b).hexdigest()
    return json.loads(b) if src.suffix == ".json" else b.decode()


def addpair(words):
    a, b = map(norm, words)
    topics.update((a, b))
    pairs.add(tuple(sorted((a, b))))


def utterances(obj):
    if isinstance(obj, dict):
        if isinstance(obj.get("qa"), list) and len(obj["qa"]) == 2:
            yield tuple(map(norm, obj["qa"]))
        for child in obj.values():
            yield from utterances(child)
    if isinstance(obj, list):
        for a, b in zip(obj, obj[1:]):
            if (
                isinstance(a, dict)
                and isinstance(b, dict)
                and a.get("role") == "user"
                and b.get("role") == "assistant"
            ):
                yield norm(a["content"]), norm(b["content"])
        for child in obj:
            yield from utterances(child)


for name in ("topics", "additional_topics", "reserved_topics"):
    for line in read("data/stimuli/" + name + ".txt").splitlines():
        if not line or line.startswith("#"):
            continue
        cols = line.split("|")
        if len(cols) >= 4:
            addpair((cols[0], cols[2]))
        elif len(cols) == 2:
            addpair(cols)
for name in ("materials", "screened_materials"):
    for f in read("results/ada_associations_v1/" + name + ".json"):
        addpair(f["topics"])
        prior_exchanges.update(utterances(f["versions"]))
for f in read("results/ada_associations_v2/materials.json"):
    topics.add(norm(f["setting"]))
    prior_exchanges.update(utterances(f["versions"]))
for f in read("results/ada_associations_v3/family_registry.json"):
    topics.add(norm(f["topic"]))
    prior_exchanges.update(utterances(f["histories"]))
for f in read("data/phase4/families.json"):
    addpair([r["topic"] for r in f["domains"]])
    prior_exchanges.update(utterances(f["versions"]))
by_split = {}
for f in read("data/phase5/families.json"):
    labels = [norm(x) for x in f["topics"]]
    z = by_split.setdefault(
        f["split"],
        dict(
            families=0,
            exact_topic_matches=[],
            exact_pair_matches=[],
            exchanges=0,
            exact_exchange_matches=[],
        ),
    )
    z["families"] += 1
    z["exact_topic_matches"].extend(
        [dict(family=f["id"], label=t) for t in labels if t in topics]
    )
    if tuple(sorted(labels)) in pairs:
        z["exact_pair_matches"].append(f["id"])
    for w, version in enumerate(f["versions"]):
        for side, scripts in enumerate(version):
            for index, cell in enumerate(scripts):
                z["exchanges"] += 1
                if tuple(map(norm, cell["qa"])) in prior_exchanges:
                    z["exact_exchange_matches"].append([f["id"], w, side, index])
result = dict(
    source_sha256=sources,
    prior_unique_topic_or_setting_labels=len(topics),
    prior_unique_pairs=len(pairs),
    prior_unique_exchanges=len(prior_exchanges),
    phase5=by_split,
    scope="Unicode, punctuation, whitespace and case normalized. The comparisons are for exact labels, topic pairs and whole topical Q/A exchanges. Broad themes can recur. Deliberately reused neutral suffixes and factual anchors are outside the Phase 5 topical-exchange inventory.",
)
(out / "provenance.json").write_text(json.dumps(result, indent=2) + "\n")
print(
    {
        k: (
            v["families"],
            len(v["exact_topic_matches"]),
            len(v["exact_pair_matches"]),
            len(v["exact_exchange_matches"]),
        )
        for k, v in by_split.items()
    }
)
