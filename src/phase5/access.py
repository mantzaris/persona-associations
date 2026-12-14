"""Block the changed tokens or common control keys at different stages of the same forward."""

from phase4.mechanism import AccessReader, neutral_segment, masked_answer
from phase4.design import chat_prefix
from phase3.material import messages
from .design import CFG, context, PRIMARY
from .acquire import instruments
from .common import *


def run(args, device):
    m, split = args
    if split == "evaluation":
        from .registration import check

        check()
        assert read(OUT / f"access/{m}/P000.json")["valid"]
    fs = [f for f in read(DATA / "families.json") if f["split"] == split][
        : 1 if split == "development" else CFG["access_families"]
    ]
    sub = AccessReader(m, "fp32")
    cs, menus = instruments("core", split)
    for f in fs:
        dest = OUT / "access" / m / f["id"]
        if dest.with_suffix(".json").exists() and dest.with_suffix(".npz").exists():
            continue
        i = f["index"]
        ai = i % 2
        pr = (i // 2) % 2
        qs = [ORIGINAL["prompts"][pr].format(c) for c in cs]
        views = {}
        hidden = []
        rows = []
        for r in (0, 1):
            packs = [context(sub, f, r, a, 8, ai, "standard") for a in PRIMARY]
            tr = packs[0][0]
            start = len(chat_prefix(sub, messages(tr[:1])))
            end = len(chat_prefix(sub, messages(tr[:5])))
            neutral = neutral_segment(sub, tr[:1], end - start)
            for arm, (ex, h, prompt, full, canon, apos) in zip(PRIMARY, packs):
                assert full[:start] == packs[0][3][:start] and full[end:] == packs[0][3][end:]
                avail = list(range(2, start)) + list(range(end, len(chat_prefix(sub, messages(ex)))))
                ell = min(end - start, len(avail))
                keys = list(range(start, end))

                def pol(key, suffix, probe):
                    return dict(start=end, keys=key, suffix=suffix, probe=probe)

                methods = {
                    "full": None,
                    "suffix": pol(keys, True, False),
                    "probe": pol(keys, False, True),
                    "both": pol(keys, True, True),
                    "matched_early": pol(keys[:ell], False, True),
                    "unrelated": pol(avail[-ell:], False, True),
                    "neutral": None,
                }
                for method, policy in methods.items():
                    completed = full if method != "neutral" else full[:start] + neutral + full[end:]
                    sub.replacement = (full, completed)
                    try:
                        res = sub.measure(h, completed, apos, qs, menus, policy=policy)
                        ans = masked_answer(sub, completed[: len(prompt)], canon, policy)
                    finally:
                        sub.replacement = None
                    views.setdefault(method, []).append(res["p"])
                    rows.append(
                        dict(
                            r=r,
                            arm=arm,
                            method=method,
                            exact=ans["exact"],
                            ids=ans["ids"],
                            span=[start, end],
                            keys=0 if not policy else len(policy["keys"]),
                        )
                    )
                # Actual content tokens, with last-token prediction positions separately identified.
                row = sub.prompt(h, qs[0])
                qids = sub.enc(ORIGINAL["anchors"][ai][0])
                pids = sub.enc(qs[0])

                def locate(seq, part):
                    for j in range(len(seq) - len(part), -1, -1):
                        if seq[j : j + len(part)] == part:
                            return j + len(part) - 1
                    # Native templates may fuse boundary whitespace with the final punctuation.
                    for j in range(len(seq) - 1, -1, -1):
                        if seq[j] in part[-2:]:
                            return j
                    raise ValueError("question boundary")

                indices = [locate(prompt, qids), apos, locate(row, pids), len(row) - 1]
                with sub.vectors(tensor([indices], torch.long)) as cap:
                    sub.core(input_ids=tensor([row], torch.long), use_cache=False)
                hidden.append(torch.stack([cap[l][0] @ sub.sketch for l in sub.layers]))
        arr = {k: torch.stack(v).unflatten(0, (2, 4)) for k, v in views.items()}
        arr["hidden"] = torch.stack(hidden).unflatten(0, (2, 4))
        errors = {k: float((arr[k] - arr[k][:, :1]).abs().max()) for k in ("both", "neutral")}
        assert max(errors.values()) < 1e-4, errors
        checkpoint(dest.with_suffix(".npz"), **arr)
        put(
            dest.with_suffix(".json"),
            dict(
                family=f["id"],
                model=m,
                split=split,
                rows=rows,
                valid=True,
                errors=errors,
                layers=sub.layers,
                projection=32,
                positions=[
                    "last factual question token",
                    "supplied factual digit",
                    "last banana query token",
                    "response prediction",
                ],
                device=device,
            ),
        )
        print(m, split, "access", f["id"], flush=True)
