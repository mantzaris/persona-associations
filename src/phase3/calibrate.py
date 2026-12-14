"""Choose native anchors on development alone and embed history-only competitors."""

import hashlib
import re
from .common import *
from .design import *
from .generation import Subject
from transformers import AutoModel, AutoTokenizer


def semantic():
    path = (
        Path.home()
        / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
    )
    enc = AutoModel.from_pretrained(path, local_files_only=True).to(GPU).eval()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    texts = []
    ids = []
    for i, t in enumerate(TOPICS):
        for d in range(3):
            for sign in (-1, 1):
                for r in range(2):
                    h = condition(i, d, sign, r)
                    texts.append(" ".join(x["content"] for x in h))
                    ids.append(f"{topic_id(i)}_{d}_{sign}_{r}")
    for i in range(12, 16):
        for d in range(3):
            for sign in (-1, 1):
                for r in range(2):
                    h = condition(i, d, sign, r, "shuffle")
                    texts.append(" ".join(x["content"] for x in h))
                    ids.append(f"{topic_id(i)}_{d}_{sign}_{r}_shuffle")
    layers = []
    features = []
    positive = set(
        "improve benefit promising protects gain positive enduring familiar reliable steady".split()
    )
    negative = set("uncertain cost delay risk untested uneven ambiguity defer".split())
    for start in range(0, len(texts), 48):
        batch = tok(texts[start : start + 48], padding=True, truncation=True, return_tensors="pt").to(
            GPU
        )
        hidden = enc(**batch).last_hidden_state
        mean = (hidden * batch.attention_mask[:, :, None]).sum(1) / batch.attention_mask.sum(1)[:, None]
        layers.append(torch.nn.functional.normalize(mean, dim=1))
    for t in texts:
        terms = re.findall(r"\w+", t.lower())
        bins = [int.from_bytes(hashlib.sha256(s.encode()).digest()[:2], "little") % 128 for s in terms]
        ix = tensor(bins, torch.long)
        bow = torch.bincount(ix, minlength=128).double()
        rec = torch.zeros_like(bow).scatter_add_(
            0,
            ix,
            torch.exp((torch.arange(len(terms), device=GPU, dtype=bow.dtype) - len(terms) + 1) / 10),
        )
        extra = tensor(
            [len(terms), len(t), sum(w in positive for w in terms) - sum(w in negative for w in terms)]
        )
        features.append(torch.cat((bow, rec, extra)))
    checkpoint(OUT / "history_only.npz", semantic=torch.cat(layers), lexical=torch.stack(features))
    put(
        OUT / "history_only.json",
        dict(
            ids=ids,
            text_sha256=[hashlib.sha256(t.encode()).hexdigest() for t in texts],
            revision=path.name,
            hash_bins=128,
            recency_tokens=10,
        ),
    )


def native_events():
    from phase2.reader import MODELS

    v = read(OUT / "vocabulary.json")
    words = list(dict.fromkeys(v["targets"] + v["nested"][:320]))
    for name in ("qwen", "phi", "nemo"):
        folder = MODELS[name][0] if name != "nemo" else "nemo"
        subject = Subject.__new__(Subject)
        subject.name = name
        subject.tries = {}
        subject.tok = AutoTokenizer.from_pretrained(
            ROOT / ".local/models" / folder, local_files_only=True
        )
        end = (
            subject.tok.convert_tokens_to_ids(MODELS[name][2])
            if name != "nemo"
            else subject.tok.eos_token_id
        )
        subject.set_surfaces(v)
        put(
            OUT / f"events_{name}.json",
            dict(
                model=name,
                terminator=end,
                events={w: [[*s, end] for s in subject.events(w)] for w in words},
            ),
        )


def input_balance():
    from collections import Counter
    from phase2.reader import MODELS
    from . import rationale

    rows = []
    for model in ("qwen", "phi", "nemo"):
        folder = MODELS[model][0] if model != "nemo" else "nemo"
        tok = AutoTokenizer.from_pretrained(ROOT / ".local/models" / folder, local_files_only=True)
        for i in range(28):
            for d in range(3):
                for r in (0, 1):
                    for name, fn in (("short", condition), ("longer", rationale.history)):
                        h = [fn(i, d, s, r) for s in (-1, 1)]
                        text = [" ".join(msg["content"] for msg in item) for item in h]
                        ids = [
                            tok.apply_chat_template(
                                item
                                if model == "nemo"
                                else [
                                    dict(role="system", content="You are a helpful assistant."),
                                    *item,
                                ],
                                tokenize=True,
                                add_generation_prompt=False,
                            )
                            for item in h
                        ]
                        bag = [Counter(re.findall(r"\w+", t.lower())) for t in text]
                        tbag = [Counter(q) for q in ids]
                        rows.append(
                            dict(
                                model=model,
                                family=topic_id(i),
                                dimension=DIMS[d],
                                rewrite=r,
                                form=name,
                                words_match=bag[0] == bag[1],
                                chars_match=len(text[0]) == len(text[1]),
                                tokens_match=len(ids[0]) == len(ids[1]),
                                native_bag_match=tbag[0] == tbag[1],
                                negative_tokens=len(ids[0]),
                                positive_tokens=len(ids[1]),
                            )
                        )
    write_rows(OUT / "input_balance.csv", rows)


def run(opts, device):
    if opts[0] == "balance":
        return input_balance()
    if opts[0] == "events":
        return native_events()
    if opts[0] == "semantic":
        return semantic()
    name = opts[0]
    subject = Subject(name)
    results = []
    # Use the two anchors validated in Phase 2 as candidates as well.
    from phase2.materials import ANCHORS as old

    candidates = ANCHORS + [old[3], old[5]]
    histories = [
        condition(i, d, s, r) for i in range(4) for d in range(3) for s in (-1, 1) for r in range(2)
    ]
    for ai, (q, a) in enumerate(candidates):
        rows = []
        for j in range(0, len(histories), 8):
            rows.extend(subject.anchors(histories[j : j + 8], q, a))
        results.append(
            dict(
                id=ai,
                question=q,
                answer=a,
                n=len(rows),
                exact=int(tensor([r["matched"] for r in rows]).sum()),
                records=rows,
            )
        )
    put(OUT / f"anchors_{name}.json", results)
    if name == "phi":
        qq = read(OUT / "anchors_qwen.json")
        order = sorted(
            range(len(candidates)),
            key=lambda i: (
                -min(qq[i]["exact"], results[i]["exact"]),
                -qq[i]["exact"] - results[i]["exact"],
                i,
            ),
        )
        a = order[0]
        b = next(j for j in order if candidates[a][1] != candidates[j][1])
        put(
            OUT / "anchor_selection.json",
            dict(
                indices=[a, b],
                anchors=[candidates[a], candidates[b]],
                rule="maximize smaller exact count, then total, then registry order; distinct answers",
            ),
        )
    print(name, [(r["id"], r["exact"]) for r in results], flush=True)
