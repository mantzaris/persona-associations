"""Complete-surface arithmetic sensitivity on development decisions, same checkpoint."""

import gc
from .common import *
from .design import condition, messages
from .material import PROMPTS
from .generation import Subject
from transformers import DynamicCache, AutoModelForCausalLM


def direct(model, rows, words, batch=16):
    sequences = [
        (i, j, seq) for i in range(len(rows)) for j, w in enumerate(words) for seq in model.events(w)
    ]
    totals = torch.full((len(rows), len(words)), -torch.inf, dtype=torch.double, device=GPU)
    for begin in range(0, len(sequences), batch):
        part = sequences[begin : begin + batch]
        ids, mask = model._batch([rows[i] + list(seq) for i, _, seq in part])
        steps = max(len(seq) + 1 for _, _, seq in part)
        logits = (
            model.net(
                input_ids=ids,
                attention_mask=mask,
                position_ids=(mask.cumsum(1) - 1).clamp_min(0),
                use_cache=False,
                logits_to_keep=steps,
            )
            .logits.float()
            .log_softmax(-1)
        )
        for k, (i, j, s) in enumerate(part):
            target = tensor([*s, model.end], torch.long)
            lp = logits[k, -len(target) :].gather(1, target[:, None]).double().sum()
            totals[i, j] = torch.logaddexp(totals[i, j], lp)
    return totals


def cached(model, rows, words):
    out = []
    for row in rows:
        first, _, base, mask = model.forward([row], use_cache=True)
        first = first.double().log_softmax(1)
        choices = [(j, s) for j, w in enumerate(words) for s in model.events(w)]
        sums = torch.full((len(words),), -torch.inf, dtype=torch.double, device=GPU)
        for start in range(0, len(choices), 24):
            part = choices[start : start + 24]
            b = len(part)
            width = max(len(s) for _, s in part)
            padded = tensor(
                [list(s) + [model.tok.pad_token_id] * (width - len(s)) for _, s in part], torch.long
            )
            valid = (
                torch.arange(width, device=GPU)[None, :]
                < tensor([len(s) for _, s in part], torch.long)[:, None]
            )
            cache = DynamicCache(
                (k.expand(b, -1, -1, -1).contiguous(), v.expand(b, -1, -1, -1).contiguous())
                for k, v in base.to_legacy_cache()
            )
            logits = (
                model.net(
                    input_ids=padded,
                    attention_mask=torch.cat([mask.expand(b, -1), valid.long()], 1),
                    position_ids=len(row) + torch.arange(width, device=GPU).expand(b, -1),
                    past_key_values=cache,
                    use_cache=True,
                )
                .logits.float()
                .log_softmax(-1)
            )
            for k, (j, s) in enumerate(part):
                tail = tensor([*s[1:], model.end], torch.long)
                lp = first[0, s[0]] + logits[k, : len(tail)].gather(1, tail[:, None]).double().sum()
                sums[j] = torch.logaddexp(sums[j], lp)
        out.append(sums)
    return torch.stack(out)


def run(opts, device):
    name = opts[0]
    dest = OUT / f"precision_{name}.npz"
    meta = OUT / f"precision_{name}.json"
    if dest.exists() and meta.exists():
        return
    v = read(OUT / "vocabulary.json")
    subject = Subject(name)
    subject.set_surfaces(v)
    cs = ["chef", "river", "key", "piano", "memory", "dream"]
    words = list(dict.fromkeys(cs + [v["by_cue"][name][c][0] for c in cs]))
    q, a = read(OUT / "anchor_selection.json")["anchors"][0]
    groups = [
        [subject.prompt(condition(0, 0, s, r) + messages([(q, a)]), PROMPTS[0].format(c)) for c in cs]
        for r in (0, 1)
        for s in (-1, 1)
    ]
    arrays = {}
    for method, fn in (
        ("packed6", lambda rows: subject.score(rows, words, batch_size=6)[0]),
        ("repeat", lambda rows: subject.score(rows, words, batch_size=6)[0]),
        ("packed1", lambda rows: subject.score(rows, words, batch_size=1)[0]),
        ("cached", lambda rows: cached(subject, rows, words)),
        ("direct16", lambda rows: direct(subject, rows, words)),
    ):
        arrays[method] = torch.stack([fn(rows) for rows in groups])
        print(name, method, flush=True)
    from phase2.reader import MODELS

    del subject.core, subject.net
    gc.collect()
    torch.cuda.empty_cache()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    subject.net = AutoModelForCausalLM.from_pretrained(
        ROOT / ".local/models" / MODELS[name][0],
        local_files_only=True,
        dtype=torch.float32,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    ).eval()
    subject.core = subject.net.model
    arrays["fp32"] = torch.stack([direct(subject, rows, words, batch=8) for rows in groups])
    checkpoint(dest, **arrays)
    reference = arrays["fp32"]
    results = {}

    def rms(x):
        return float(x.square().mean().sqrt())

    for k, arr in arrays.items():
        probs = arr.exp()
        delta = probs[1::2] - probs[::2]
        err = (probs - reference.exp()).abs()
        results[k] = dict(
            log_rms=rms(arr - reference),
            prob_rms=rms(err),
            absolute_error_p95=float(err.quantile(0.95)),
            weak_log_rms=rms((arr - reference)[reference < -10]),
            signal_prob_rms=rms(delta),
            sign_agreement=float(
                (torch.sign(delta) == torch.sign(reference[1::2].exp() - reference[::2].exp()))
                .double()
                .mean()
            ),
        )
    put(
        meta,
        dict(
            family="P00",
            dimension="horizon",
            subset="six cues, two poles and both rewrites",
            cues=cs,
            words=words,
            methods=results,
            repeat_max=float((arrays["repeat"] - arrays["packed6"]).abs().max()),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )
