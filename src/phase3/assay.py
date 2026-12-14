"""Independent branches after the same supplied answer, with exact-generation eligibility."""

import hashlib
import time
from .common import *
from .material import CORE, PROMPTS
from .design import *
from .generation import Subject, sample


def check_lock():
    import subprocess

    freeze = read(OUT / "freeze_receipt.json")
    for path, expected in freeze["files"].items():
        if file_hash(ROOT / path) != expected:
            raise RuntimeError(f"Frozen study input changed: {path}")
    saved = subprocess.check_output(
        ["git", "show", "HEAD:results/ada_associations_v3/freeze_receipt.json"], cwd=ROOT
    )
    assert saved == (OUT / "freeze_receipt.json").read_bytes(), "Prospective lock must be committed"


def surface_matrix(model, rows, words, batch=8):
    return torch.cat(
        [model.score(rows, words[j : j + 24], batch_size=batch)[0] for j in range(0, len(words), 24)], 1
    )


def state_features(subject, h, completed, anchor, cues, free):
    # Native tokenizer character offsets distinguish actual content from role markers.
    q, answer = anchor
    queries = [PROMPTS[0].format(w) for w in cues]
    rows = [subject.prompt(completed, t) for t in queries]
    positions = []
    for row, query, w in zip(rows, queries, cues):
        rendered = subject.tok.apply_chat_template(
            subject.chat_items(completed + [dict(role="user", content=query)]),
            tokenize=False,
            add_generation_prompt=True,
        )
        tok = subject.tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
        if tok.input_ids != row:
            raise ValueError("Native render and offsets differ")

        def end_of(fragment, before=None):
            pos = rendered.rfind(fragment, 0, before) if before is not None else rendered.rfind(fragment)
            if pos < 0:
                raise ValueError(fragment)
            target = pos + len(fragment) - 1
            return next(k for k, (a, b) in enumerate(tok.offset_mapping) if a <= target < b)

        qi = rendered.rfind(q)
        probe = rendered.rfind(query)
        prior = end_of(h[-1]["content"], qi) if h else 0
        question = end_of(q)
        ai = end_of(answer, probe)
        term = next(k for k in range(ai + 1, len(row)) if row[k] == subject.end)
        ci = end_of(w, probe + query.index(w) + len(w))
        positions.append([prior, question, ai, term, ci, len(row) - 1, len(row)])
    ids, mask = subject._batch([row + [f["ids"][0]] for row, f in zip(rows, free)])
    idx = tensor(positions, torch.long) + (ids.shape[1] - mask.sum(1))[:, None]
    with subject.vectors(idx) as captured:
        subject.core(
            input_ids=ids,
            attention_mask=mask,
            position_ids=(mask.cumsum(1) - 1).clamp_min(0),
            use_cache=False,
        )
    hiddens = torch.stack([captured[k] for k in subject.layers])
    if not subject.projections:
        rng = torch.Generator(device=GPU).manual_seed(SEED + 5)
        subject.projections["h"] = (
            torch.randn(hiddens.shape[-1], 24, generator=rng, device=GPU) / 24**0.5
        )
    proj = hiddens @ subject.projections["h"]
    cue = hiddens[:, :, 4]
    unit = torch.nn.functional.normalize(cue, dim=-1)
    return dict(
        anchor_states=proj[:, 0, :4].float(),
        cue_states=proj[:, :, 4:].float(),
        cosine=(unit @ unit.transpose(-1, -2)).float(),
        centroid=proj[:, :, 4].mean(1),
    )


def behaviors(subject, h, d):
    probes = [CHECKS[d], *BEHAV[d]]
    qs = [choice(stem, pos, neg, order) for stem, pos, neg in probes for order in (0, 1)]
    rows = [subject.prompt(h, q) for q in qs]
    logs = subject.score(rows, ["A", "B"], batch_size=6)[0]
    free = sample(subject, rows, 0, SEED, 9)
    # Open advice has a separate prompt and never mentions the response labels.
    advice = sample(
        subject,
        [subject.prompt(h, BEHAV[d][0][0] + " Give your own recommendation in one short sentence.")],
        0,
        SEED,
        22,
    )[0]
    return dict(choice_logp=logs.float()), dict(choice_free=free, advice=advice)


def measure(subject, topic, d, sign, r, ai, kind, device, v):
    name = subject.name
    stem = f"{topic_id(topic)}_{d}_{sign}_{r}_{ai}_{kind}"
    base = OUT / "assay" / name
    item = base / (stem + ".json")
    arr = base / (stem + ".npz")
    if item.exists() and arr.exists():
        return
    q, a = read(OUT / "anchor_selection.json")["anchors"][ai]
    h = condition(topic, d, sign, r, kind)
    before = time.monotonic()
    forward = subject.forward_tokens
    anchor = subject.anchors([h], q, a)[0]
    completed = h + messages([(q, a)])
    cs = v["core"]
    targets = v["targets"]
    rows = [subject.prompt(completed, PROMPTS[0].format(c)) for c in cs]
    free = sample(subject, rows, 0, SEED)
    seed = SEED + int(hashlib.sha256(stem.encode()).hexdigest()[:7], 16)
    draws = sample(subject, rows, 0.8, seed)
    scores = surface_matrix(subject, rows, targets, batch=6 if name != "nemo" else 3)
    assert (scores.double().exp().sum(1) <= 1.0001).all()
    features = state_features(subject, h, completed, (q, a), cs, free)
    if d >= 0:
        beh_arrays, beh_meta = behaviors(subject, completed, d)
    else:
        beh_arrays = {}
        beh_meta = {}
    checkpoint(arr, logp=scores.float(), **features, **beh_arrays)
    put(
        item,
        dict(
            id=stem,
            topic=topic_id(topic),
            split=split(topic),
            dimension=d,
            sign=sign,
            rewrite=r,
            anchor_index=ai,
            kind=kind,
            history=h,
            factual_question=q,
            factual_answer=a,
            anchor=anchor,
            free=free,
            sampled=draws,
            **beh_meta,
            seconds=time.monotonic() - before,
            forward_tokens=subject.forward_tokens - forward,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


def run(opts, device):
    model, stage = opts[:2]
    if stage in ("evaluate", "anchors", "controls", "replicate"):
        check_lock()
    subject = Subject(model)
    v = read(OUT / "vocabulary.json")
    subject.set_surfaces(v)
    limits = {
        "pilot": [0],
        "develop": range(8),
        "validate": range(8, 12),
        "evaluate": range(12, 28),
        "anchors": range(12, 16),
        "controls": range(12, 16),
        "replicate": range(12, 20),
        "nemo_dev": range(4),
        "nemo_val": range(8, 10),
    }
    for i in limits[stage]:
        items = [(d, s, r, 0, "ordinary") for d in range(3) for s in (-1, 1) for r in range(2)]
        if stage == "pilot":
            items = [(0, 1, 0, 0, "ordinary")]
        elif stage == "anchors":
            items = [(d, s, r, 1, "ordinary") for d in range(3) for s in (-1, 1) for r in range(2)]
        elif stage == "controls":
            items = [(d, s, r, 0, "shuffle") for d in range(3) for s in (-1, 1) for r in range(2)] + [
                (0, 0, 0, 0, "reset")
            ]
        else:
            items.append((0, 0, 0, 0, "neutral"))
        for d, s, r, ai, kind in items:
            measure(subject, i, d, s, r, ai, kind, device, v)
        print(model, stage, topic_id(i), flush=True)
