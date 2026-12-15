"""Per-history truncated SVD with its actual storage cost and an observed-row-only cue decoder."""

from .common import *
from .inference import cohort
from .compression import cos, compare, full_metrics
from phase6.graph import partitions, weights


def lowrank(x, r):
    u, s, vt = torch.linalg.svd(x, full_matrices=False)
    return (u[..., :r] * s[..., None, :r]) @ vt[..., :r, :]


def run(args, device):
    stage = args[0] if args else "archive"
    rows = []
    for m in MODELS:
        _, p, ok, sp = old(m)
        p = p[..., :64]
        train = sp["train"] & ok
        test = sp["test"] & ok
        if stage == "fresh":
            pp, e = cohort(m, "core", read(OUT / "design.json")["assigned"])
            p = torch.cat((p, pp))
            train = torch.cat((train, torch.zeros_like(e)))
            test = torch.cat((torch.zeros_like(ok), e))
        x = p.sqrt()
        y = contrast(p).flip(1)
        ref = load_arrays(V6 / "calibration" / (m + ".npz"))
        pr = partitions(64)
        origin = full_metrics(x.flatten(2), ref, pr)

        # Batched decompositions are taken once for each observed support, and factors are truncated
        # at several ranks without observing any target row in the disjoint-cue decoder.
        def factors(yy):
            return torch.linalg.svd(yy, full_matrices=False)

        def decode(xx, r):
            u, s, vt = xx
            return (u[..., :r] * s[..., None, :r]) @ vt[..., :r, :]

        all_f = factors(x)
        supports = [factors(x[:, :, s]) for s, t in pr]
        rankset = (1, 2, 4, 8, 16, 32)
        for r in rankset:
            z = decode(all_f, r).unflatten(1, (2, 2))
            pred = z[:, :, 0] - z[:, :, 1]

            def comp(a, b):
                return (
                    cos(a.flatten(2), b.flatten(2)).mean(1),
                    (a - b).square().mean((1, 2, 3)),
                    a.square().mean((1, 2, 3)),
                )

            same = comp(pred, y)
            part_values = []
            for ix, (s, t) in enumerate(pr):
                zz = decode(supports[ix], r).unflatten(1, (2, 2))
                out = weights("crossridge", ref, (s, t)) @ (zz[:, :, 0] - zz[:, :, 1])
                part_values.append(comp(out, y[:, :, t]))
            dis = [torch.stack(v).mean(0) for v in zip(*part_values)]
            for j, (name, val) in enumerate(
                (("same_cues", same), ("disjoint_cues_shared_responses", dis))
            ):
                nrow = 64 if j == 0 else 32
                rows.append(
                    dict(
                        model=m,
                        cohort=stage,
                        lane=name,
                        rank=r,
                        dynamic_entries=(nrow + 64 + 1) * r,
                        intrinsic_degrees=(nrow + 64 - r) * r,
                        shared_svd_parameters=0,
                        **compare(val, origin[j], test, train, 427, 1e-9),
                    )
                )
    put(OUT / ("svd_cost_" + stage + ".json"), dict(device=device, rows=rows))
    rows_csv("svd_cost_" + stage + ".csv", rows)
