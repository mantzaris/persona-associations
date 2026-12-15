"""Independent terminated-event check, assay repeat, and per-family numerical envelope."""

from phase3.precision import direct
from .assay import NetworkReader, history, observe, PROMPT
from .common import *


def run(args, device):
    model, fid = args
    f = next(f for f in read(DATA / "families.json") if f["id"] == fid)
    if f["split"] == "evaluation":
        from .registration import check

        check()
    menu = read(OUT / "instrument.json")
    cs, ws = menu["cues"], menu["words"]
    original = load_arrays(OUT / "core" / model / (fid + ".npz"))["p"]
    sub = NetworkReader(model, "fp32")
    second = []
    independent = []
    recomputed = []
    for j, (r, a) in enumerate((r, a) for r in (0, 1) for a in ("AB", "BA")):
        _, v = observe(sub, f, r, a, 8, cs, ws, group=1)
        second.append(v["p"])
        _, _, hist, _, _, _, _ = history(sub, f, r, a, 8)
        cues = [0, len(cs) // 3, len(cs) - 1]
        words = [0, 1, 8, len(cs) // 2, len(ws) - 1]
        prompts = [sub.prompt(hist, PROMPT.format(cs[i])) for i in cues]
        reference = direct(sub, prompts, [ws[k] for k in words], batch=3).exp()
        independent.append(reference)
        recomputed.append(original[j, cues][:, words])
    alternative = torch.stack(second)
    error = float((alternative - original).abs().max())
    direct_error = float((torch.stack(independent) - torch.stack(recomputed)).abs().max())
    # Repeat on the same grouping for the first three target rows.
    _, repeat = observe(sub, f, 0, "AB", 8, cs[:3], ws, group=2)
    rep = float((repeat["p"] - original[0, :3]).abs().max())
    assert max(error, direct_error, rep) < 3e-4, (model, fid, error, direct_error, rep)
    checkpoint(
        OUT / "precision" / model / (fid + ".npz"),
        alternate=alternative,
        direct=torch.stack(independent),
    )
    put(
        OUT / "precision" / model / (fid + ".json"),
        dict(
            device=device,
            full_group_error=error,
            direct_error=direct_error,
            repeat_error=rep,
            cues=cues,
            words=words,
        ),
    )
