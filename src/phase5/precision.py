"""Independent single-sequence teacher forcing, native batch/cache/repeat sensitivity."""

from phase3.precision import direct
from phase4.engine import Reader
from .acquire import instruments
from .cohort import Family
from .design import PRIMARY, context
from .common import *


def run(args, device):
    m, fid = args
    f = next(f for f in read(DATA / "families.json") if f["id"] == fid)
    if f["split"] == "evaluation":
        from .registration import check

        check()
    sub = Reader(m, "bf16" if m == "nemo" else "fp32")
    cs, menus = instruments("core", f["split"])
    base = Family(m, f).get()
    variants = []
    direct_errors = []
    repeat = None
    for r in (0, 1):
        for k, arm in enumerate(PRIMARY):
            i = f["index"]
            tr, h, prompt, complete, canon, apos = context(sub, f, r, arm, 8, i % 2, "standard")
            qs = [ORIGINAL["prompts"][(i // 2) % 2].format(c) for c in cs]
            v = sub.measure(h, complete, apos, qs, menus, cached=False, group=1)
            variants.append(v["p"])
            if r == k == 0:
                repeat = float((sub.measure(h, complete, apos, qs, menus)["p"] - base[r, k]).abs().max())
            for j in (1, 4):
                x = direct(sub, [sub.prompt(h, qs[j])], menus[j][:1], batch=2).exp()[0, 0]
                direct_errors.append((base[r, k, j, 0] - x).abs())
    var = torch.stack(variants).reshape_as(base)
    e = [decomposition(p[:, :2]) for p in (base, var)]
    dv = [upper(rdm(p)) for p in (base, var)]
    info = dict(
        model=m,
        family=fid,
        device=device,
        repeat=repeat,
        batch_cache_max=float((base - var).abs().max()),
        direct_cases=len(direct_errors),
        direct_max=float(torch.stack(direct_errors).max()),
        margin_error=float((e[0].sum() - e[1].sum()).abs()),
        cue_error=float((e[0].sum(-1) - e[1].sum(-1)).abs().max()),
        distance_error=float((dv[0] - dv[1]).abs().max()),
        rho_error=float((corr(*dv[0]) - corr(*dv[1])).abs()),
    )
    if m != "nemo":
        assert max(repeat, info["batch_cache_max"], info["direct_max"]) < 1e-4, info
    put(OUT / "precision" / (m + "_" + fid + ".json"), info)
