"""Intervene on earlier text, direct probe access, common-suffix propagation and one activation."""

from contextlib import contextmanager
from .common import *
from .engine import Reader
from .design import turns, chat_prefix, assignment, NEUTRAL
from .secondary import condition
from .acquisition import gate
from phase3.material import messages


class AccessReader(Reader):
    replacement = None

    def prompt(self, history, text):
        row = super().prompt(history, text)
        if self.replacement is not None:
            old, new = self.replacement
            assert row[: len(old)] == old
            return new + row[len(old) :]
        return row


def neutral_segment(sub, initial, width):
    end = chat_prefix(sub, messages(initial + NEUTRAL[:4]))
    begin = chat_prefix(sub, messages(initial))
    assert end[: len(begin)] == begin
    part = end[len(begin) :]
    protected = set(sub.tok.all_special_ids)
    if len(part) > width:
        remove = len(part) - width
        candidates = [i for i, v in enumerate(part) if v not in protected]
        assert len(candidates) >= remove
        discard = set(candidates[-remove:])
        return [x for j, x in enumerate(part) if j not in discard]
    # Insert neutral punctuation before the last message terminator. All role markers remain.
    stop = max(j for j, x in enumerate(part) if x == sub.end)
    filler = sub.enc(" .")[-1]
    return part[:stop] + [filler] * (width - len(part)) + part[stop:]


def masked_answer(sub, prompt, canon, policy):
    ids = list(prompt)
    emitted = []
    for j in range(7):
        n = len(ids)
        mask = None
        if policy and policy["suffix"]:
            vis = torch.ones(n, n, device=GPU, dtype=torch.bool).tril()
            vis[policy["start"] :, policy["keys"]] = False
            mask = sub.allowed_mask(vis)
        logits = sub.net(
            input_ids=tensor([ids], torch.long), attention_mask=mask, use_cache=False, logits_to_keep=1
        ).logits[0, -1]
        t = int(logits.argmax())
        emitted.append(t)
        ids.append(t)
        if t in sub.stops:
            break
    return dict(ids=emitted, expected=canon, exact=emitted == canon)


@contextmanager
def replace_vector(sub, layer, pos, vector):
    def apply(_, inputs, out):
        base = out[0] if isinstance(out, tuple) else out
        a = base.clone()
        a[0, pos] = vector.to(a.dtype)
        return (a, *out[1:]) if isinstance(out, tuple) else a

    handle = sub.core.layers[layer - 1].register_forward_hook(apply)
    try:
        yield
    finally:
        handle.remove()


def run_family(sub, f, panel, validation):
    ai, pr = assignment(f)
    cues = ["key", "chef"]
    menus = [panel["words"][c] for c in cues]
    h0 = turns(f, 0, "AB", 8)
    h1 = turns(f, 0, "BA", 8)
    assert h0[0] == h1[0] and h0[5:] == h1[5:]
    start = len(chat_prefix(sub, messages(h0[:1])))
    end = len(chat_prefix(sub, messages(h0[:5])))
    assert end == len(chat_prefix(sub, messages(h1[:5])))
    pack = [condition(sub, f, 0, arm, 8, ai, pr, cues) for arm in ("AB", "BA")]
    x = pack[0][1]
    y = pack[1][1]
    assert x[:start] == y[:start] and x[end:] == y[end:] and x[start:end] != y[start:end]
    mid = end - start
    neutral = neutral_segment(sub, h0[:1], mid)
    assert len(neutral) == mid
    # Probe-only placebo uses the same number of unmasked earlier positions in both arms.
    # These positions belong to common opening or neutral turns, outside the manipulated interval.
    available = list(range(2, start)) + list(
        range(end, min(pack[0][2], len(chat_prefix(sub, messages(h0)))))
    )
    m = min(mid, len(available))

    def policy(keys, suffix, probe):
        return dict(keys=keys, start=end, suffix=suffix, probe=probe)

    policies = {
        "full": None,
        "remove": None,
        "neutral_replace": None,
        "suffix_only": policy(list(range(start, end)), True, False),
        "probe_only": policy(list(range(start, end)), False, True),
        "both": policy(list(range(start, end)), True, True),
        "equal_early_probe": policy(list(range(start, start + m)), False, True),
        "unrelated_probe": policy(available[-m:], False, True),
    }
    vals = {}
    rows = []
    errors = {}
    vectors = []
    sites = []
    for j, (hist, complete, apos, qs, prompt, canon) in enumerate(pack):
        arm = ("AB", "BA")[j]
        indices = tensor([[apos, start - 2]], torch.long)
        with sub.vectors(indices) as internal:
            sub.core(input_ids=tensor([complete], torch.long), use_cache=False)
        vectors.append(internal[sub.layers[1]][0])
        sites.append(apos)
        for name, pol in policies.items():
            new = complete
            if name == "remove":
                new = complete[:start] + complete[end:]
            elif name == "neutral_replace":
                new = complete[:start] + neutral + complete[end:]
            delta = len(new) - len(complete)
            sub.replacement = (complete, new)
            try:
                z = sub.measure(hist, new, apos + delta, qs, menus, policy=pol)
                if validation and name in ("full", "both", "suffix_only", "probe_only"):
                    direct = sub.measure(
                        hist, new, apos + delta, qs, menus, cached=False, group=1, policy=pol
                    )
                    errors[arm + "_" + name] = float((z["p"] - direct["p"]).abs().max())
            finally:
                sub.replacement = None
            natural = masked_answer(sub, new[: len(prompt) + delta], canon, pol)
            for field in ("p", "bins", "probe", "answer"):
                vals.setdefault(name + "_" + field, []).append(z[field])
            rows.append(
                dict(
                    arm=arm,
                    method=name,
                    answer=natural,
                    positions=len(new),
                    key_count=0 if pol is None else len(pol["keys"]),
                )
            )
    patchinfo = []
    for target in (0, 1):
        hist, complete, apos, qs, prompt, canon = pack[target]
        donor = 1 - target
        direction = vectors[donor][0] - vectors[target][0]
        rng = torch.Generator(device=GPU).manual_seed(
            seed(f"random patch {sub.name} {f['id']} {target}")
        )
        random = torch.randn(len(direction), device=GPU, generator=rng)
        random = random / random.norm().clamp_min(1e-15) * direction.norm()
        for key, pos, v in (
            ("identity", apos, vectors[target][0]),
            ("donor", apos, vectors[donor][0]),
            ("random", apos, vectors[target][0] + random),
            ("control_position", start - 2, vectors[target][1] + direction),
        ):
            patch = replace_vector(sub, sub.layers[1], pos, v)
            z = sub.measure(hist, complete, apos, qs, menus, patch=patch)
            vals.setdefault("patch_" + key, []).append(z["p"])
            patchinfo.append(
                dict(
                    target=("AB", "BA")[target],
                    donor=("AB", "BA")[donor],
                    control=key,
                    layer=sub.layers[1],
                    position=pos,
                    displacement=float(
                        (v - (vectors[target][0] if pos == apos else vectors[target][1])).norm()
                    ),
                )
            )
    arrays = {k: torch.stack(v) for k, v in vals.items()}
    for name in ("both", "remove", "neutral_replace"):
        errors[name + "_arms_probability"] = float(
            (arrays[name + "_p"][0] - arrays[name + "_p"][1]).abs().max()
        )
    errors["identity_patch"] = float((arrays["patch_identity"] - arrays["full_p"]).abs().max())
    # With every causal route from the differing interval blocked, every later query is invariant.
    valid = max(errors.values()) < 1e-4
    if validation:
        assert valid, errors
    return arrays, dict(
        family=f["id"],
        cues=cues,
        words=menus,
        rows=rows,
        patches=patchinfo,
        first_changed_block=start,
        common_suffix_at=end,
        early_size=mid,
        matched_placebo_size=m,
        checks=errors,
        instrument_valid=valid,
        precision="fp32",
        TF32=False,
        causal_scope="visible history; selective access and one middle-layer replacement at the factual answer",
    )


def mechanism(args, device):
    action, model = args[:2]
    assert model in ("qwen", "phi")
    dev = action == "validate"
    if not dev:
        assert action == "evaluate"
        gate("evaluation")
        decision = read(OUT / "findings.json")[model]
        if not decision["mechanism_gate"]:
            put(
                OUT / "access" / model / "gate.json",
                dict(passed=False, reason="registered raw effect failed its numerical prerequisite"),
            )
            return
        assert (OUT / "access" / model / "validation_F00.json").is_file()
    sub = AccessReader(model, "fp32")
    panel = read(OUT / "panel.json")
    for f in families("development" if dev else "evaluation", model)[: 1 if dev else 8]:
        dst = OUT / "access" / model / (("validation_" if dev else "") + f["id"])
        if dst.with_suffix(".json").exists() and dst.with_suffix(".npz").exists():
            continue
        v, meta = run_family(sub, f, panel, dev)
        checkpoint(dst.with_suffix(".npz"), **v)
        put(dst.with_suffix(".json"), meta)
        print(model, action, f["id"], meta["checks"], flush=True)
