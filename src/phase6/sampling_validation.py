"""Unrestricted autoregressive draws and exact native-event membership on assigned cues."""

from phase3.generation import sample
from .assay import NetworkReader, history, PROMPT
from .common import *


def run(args, device):
    model, fid = args
    family = next(f for f in read(DATA / "families.json") if f["id"] == fid)
    if family["split"] == "evaluation":
        from .registration import check

        check()
    menu = read(OUT / "instrument.json")
    cues, words = menu["cues"], menu["words"]
    sub = NetworkReader(model, "fp32")
    used = list(range(0, len(cues), max(1, len(cues) // 8)))[:8]
    events = {tuple(seq) + (sub.end,): j for j, w in enumerate(words) for seq in sub.events(w)}
    part = load_arrays(OUT / "core" / model / (fid + ".npz"))["p"][:, used]
    budgets = 32 if family["split"] != "evaluation" else 16
    counts = torch.zeros(4, len(used), len(words) + 1, device=GPU, dtype=torch.long)
    out = []
    for j, (r, arm) in enumerate((r, a) for r in (0, 1) for a in ("AB", "BA")):
        _, _, full, _, _, _, _ = history(sub, family, r, arm, 8)
        for c, ix in enumerate(used):
            row = sub.prompt(full, PROMPT.format(cues[ix]))
            for start in range(0, budgets, 8):
                seed = CFG["seed"] + family["index"] * 4000 + j * 650 + c * 64 + start
                draws = sample(sub, [row] * min(8, budgets - start), 1.0, seed, 12)
                indices = tensor(
                    [events.get(tuple(z["ids"]), len(words)) for z in draws], torch.long
                )
                counts[j, c] += torch.bincount(indices, minlength=len(words) + 1)
                out.extend(
                    dict(
                        writer=r,
                        arm=arm,
                        cue=cues[ix],
                        ids=z["ids"],
                        text=z["text"],
                        stopped=z["stop"],
                        seed=seed,
                        slot=z["slot"],
                    )
                    for z in draws
                )
    mass = part.sum(-1)
    residual = (counts[..., :-1].sum(-1) - budgets * mass).sum()
    sd = (budgets * (mass * (1 - mass)).sum()).sqrt()
    put(
        OUT / "sampling" / model / (fid + ".json"),
        dict(
            device=device,
            model=model,
            family=fid,
            budget=budgets,
            cues=used,
            rows=out,
            expected_captured=float(mass.mean()),
            observed_captured=float(counts[..., :-1].sum() / counts.sum()),
            independent_draw_z=float(residual / sd.clamp_min(1e-12)),
        ),
    )
    checkpoint(OUT / "sampling" / model / (fid + ".npz"), counts=counts)
