"""Validate content-card splits, native positions and semantic distinctness before evaluation."""

import sys
from pathlib import Path
import fcntl

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / ".local/python")]
from persona_associations.device import isolate

with (root / ".local/ada.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    device = isolate()
    from phase4.common import *
    from phase4.design import slots, turns, PRIMARY, assignment, bound_ids
    from phase4.engine import Reader
    from transformers import AutoTokenizer, AutoModel
    import re

    fs = read(DATA / "families.json")
    texts = []
    tokens = []
    keys = []
    assert [sum(f["split"] == s for f in fs) for s in ("development", "validation", "evaluation")] == [
        6,
        4,
        32,
    ]
    assert len({tuple(d["topic"] for d in f["domains"]) for f in fs}) == 42
    for i, f in enumerate(fs):
        for r in (0, 1):
            seq = [slots(i, a) for a in PRIMARY]
            assert all(
                sorted(v) == list(range(6)) and v[0] == seq[0][0] and v[-1] == seq[0][-1] for v in seq
            )
            for l, j in ((0, 1), (2, 3)):
                assert sorted(abs(seq[l].index(k) - seq[j].index(k)) for k in range(6)) == [
                    0,
                    0,
                    2,
                    2,
                    2,
                    2,
                ]
            for side in (0, 1):
                s = " ".join(word for t in f["versions"][r][side] for word in t["qa"])
                texts.append(s)
                keys.append([f["id"], r, side])
                ids = tensor(
                    [seed("term " + w) % 2048 for w in re.findall(r"[a-z0-9]+", s.lower())], torch.long
                )
                tokens.append(torch.bincount(ids, minlength=2048) > 0)
    path = (
        Path.home()
        / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
    )
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    with torch.inference_mode():
        net = AutoModel.from_pretrained(path, local_files_only=True, device_map={"": "cuda:0"}).eval()
        zz = []
        for j in range(0, len(texts), 32):
            b = tok(texts[j : j + 32], padding=True, return_tensors="pt").to(GPU)
            h = net(**b).last_hidden_state
            zz.append(
                torch.nn.functional.normalize(
                    (h * b.attention_mask[:, :, None]).sum(1) / b.attention_mask.sum(1)[:, None], dim=-1
                )
            )
        sem = torch.cat(zz).double().reshape(42, 2, 2, -1)
        lex = torch.stack(tokens).reshape(42, 2, 2, -1)
        within = (sem[:, 0] * sem[:, 1]).sum(-1).mean(-1)
        across = (sem[:, :, 0] * sem[:, :, 1]).sum(-1).mean(-1)
        overlap = (lex[:, 0] & lex[:, 1]).sum(-1) / (lex[:, 0] | lex[:, 1]).sum(-1)
        audit = dict(
            within_topic_across_writers_cosine_mean=float(within.mean()),
            between_topics_within_writer_cosine_mean=float(across.mean()),
            families_within_larger=int((within > across).sum()),
            lexical_jaccard_between_writers=float(overlap.mean()),
            family_values=[
                dict(
                    family=f["id"],
                    split=f["split"],
                    within_cosine=float(within[j]),
                    across_cosine=float(across[j]),
                    lexical_jaccard=float(overlap[j].mean()),
                )
                for j, f in enumerate(fs)
            ],
        )
    # Tokenization only. The held-out models have produced no subject observations here.
    native = {}
    for m in ("qwen", "phi", "nemo"):
        reader = Reader.__new__(Reader)
        reader.name = m
        reader.tok = AutoTokenizer.from_pretrained(
            ROOT / ".local/models" / CFG["models"][m][0], local_files_only=True
        )
        reader.end = (
            reader.tok.eos_token_id
            if m == "nemo"
            else reader.tok.convert_tokens_to_ids("<|im_end|>" if m == "qwen" else "<|end|>")
        )
        v = read(PRIOR / "vocabulary.json")
        panel = read(OUT / "panel.json")
        reader.surfaces = {k: v["surfaces"].get(k, []) for k in set(v["nested"] + CFG["extended"])}
        legacy = read(PRIOR / f"events_{m}.json")["events"]
        legacy.update(read(PRIOR / "dictionary_mass" / m / "additional_events.json"))
        terms = sorted(
            set(
                CFG["extended"]
                + [w for words in panel["words"].values() for w in words]
                + [w for z in panel["details"].values() for w in z["shared_ranking"]]
                + [
                    w
                    for z in panel["details"].values()
                    for arr in z["model_specific"].values()
                    for w in arr
                ]
                + v["union"]
            )
        )
        extra = {}
        seen = {}
        for w in terms:
            paths = [list(s) + [reader.end] for s in reader.events(w)]
            if legacy.get(w) != paths:
                extra[w] = paths
            for path_ in paths:
                other = seen.setdefault(tuple(path_), w)
                assert other == w, (m, w, other)
        put(
            OUT / f"event_delta_{m}.json",
            dict(
                model=m,
                registry_size=len(terms),
                disjoint_paths=len(seen),
                terminator=reader.end,
                additions_or_changes=extra,
            ),
        )
        n = 0
        mins = []
        suffix_sizes = []
        for f in fs:
            for r in (0, 1):
                for ai in (0, 1):
                    observed = [bound_ids(reader, f, r, arm, 8, ai, 0, "standard") for arm in PRIMARY]
                    ids = [v[1] for v in observed]
                    assert all(sorted(t) == sorted(ids[0]) for t in ids)
                    assert len({v[4] for v in observed}) == len({len(t) for t in ids}) == 1
                    prefix = next(i for i, (a, b) in enumerate(zip(ids[0], ids[1])) if a != b)
                    suffix = next(
                        i for i, (a, b) in enumerate(zip(reversed(ids[0]), reversed(ids[1]))) if a != b
                    )
                    mins.append(prefix)
                    suffix_sizes.append(suffix)
                    n += 1
        native[m] = dict(
            family_rewrite_anchor_quartets=n,
            comparisons=3 * n,
            smallest_common_token_prefix=min(mins),
            smallest_common_token_suffix=min(suffix_sizes),
        )
    put(
        OUT / "material_audit.json",
        dict(
            semantic=audit,
            native=native,
            source_excerpts=len(CFG["source_excerpts"]),
            subjects_queried=0,
            device=device["device"],
        ),
    )
    print(
        native,
        "within-topic similarity exceeds between-topic similarity in",
        audit["families_within_larger"],
        "of",
        len(fs),
    )
