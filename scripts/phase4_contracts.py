"""Reconstruct matched contrasts directly from compact arrays and test all registered probability laws."""

import argparse, fcntl, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / ".local/python")]
parser = argparse.ArgumentParser()
parser.add_argument("split", choices=("development", "evaluation"))
args = parser.parse_args()
with (root / ".local/ada.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    from persona_associations.device import isolate

    device = isolate()
    from phase4.common import *
    from phase4.design import assignment, turns, PRIMARY
    from phase4.study import getgroup, indexing, row_metrics, MODELS
    from phase4.cohort import history_features, time_data
    from phase4.statistics import power
    from phase4 import forecasts
    from phase4.theory import measures

    panel = read(OUT / "panel.json")
    text = history_features()
    report = {}
    split = args.split
    names = ("qwen",) if split == "development" else MODELS
    if split == "evaluation":
        principal = {(r["model"], r["family"]): r for r in read_rows(OUT / "family_estimates.csv")}
        result = read(OUT / "findings.json")
    with torch.inference_mode():
        for m in names:
            group = getgroup(m, split)
            total = 0
            maxerr = 0.0
            masserr = 0.0
            minbin = 1.0
            eligible = 0
            if split == "development":
                labels, ix, comm = indexing(panel, group)
                info = {
                    "menu_indices": ix.tolist(),
                    "words": labels,
                    "word_community": comm.tolist(),
                    "sensitive_cues": CFG["core"][:2],
                }
            for g in group:
                a = g.arrays["p"].double()
                b = g.arrays["bins"].double()
                assert a.min() >= 0 and a.sum(-1).max() <= 1 + 2e-12
                err = float((a.sum(-1) + b.sum(-1) - 1).abs().max())
                masserr = max(masserr, err)
                minbin = min(minbin, float(b.min()))
                assert err < 3e-12 and minbin >= -2e-12
                for row in g.meta["rows"]:
                    tr = turns(g.f, row["r"], row["arm"], row["lag"], row["suffix"])
                    assert (
                        digest(tr) == row["history_hash"] and digest(sorted(tr)) == row["turn_multiset"]
                    )
                    assert row["factual"]["exact"] == (
                        row["factual"]["ids"] == row["factual"]["expected"] and row["factual"]["stopped"]
                    )
                eligible += g.eligible()
                ai, pr = assignment(g.f)
                x = []
                for r in (0, 1):
                    four = []
                    for arm in PRIMARY:
                        j = next(
                            i
                            for i, row in enumerate(g.meta["rows"])
                            if (
                                row["r"],
                                row["arm"],
                                row["lag"],
                                row["anchor"],
                                row["prompt"],
                                row["suffix"],
                            )
                            == (r, arm, 8, ai, pr, "standard")
                        )
                        p = a[j]
                        four.append(torch.cat((p, (1 - p.sum(-1))[:, None]), 1))
                        total += 1
                    x.append(four)
                diff = lambda u, v: (u - v).abs().sum(-1).mean() / 2
                H = lambda u, v: (
                    (u.clamp_min(0).sqrt() - v.clamp_min(0).sqrt()).square().sum(-1) / 2
                ).mean()
                block = sum(diff(v[0], v[1]) for v in x) / 2
                ctrl = sum(diff(v[2], v[3]) for v in x) / 2
                margin = (
                    H(x[0][0], x[1][1]) + H(x[0][1], x[1][0]) - H(x[0][0], x[1][0]) - H(x[0][1], x[1][1])
                )
                expected = {
                    "block_tv": block,
                    "control_tv": ctrl,
                    "excess": block - ctrl,
                    "matching_margin": margin,
                }
                obs = (
                    row_metrics(g, info, text)[0] if split == "development" else principal[m, g.f["id"]]
                )
                maxerr = max(maxerr, max(abs(float(v) - float(obs[k])) for k, v in expected.items()))
            assert maxerr < 2e-12
            if split == "evaluation":
                assert eligible == result[m]["eligible"]
            else:
                data = time_data(group, text)
                valtime = time_data(getgroup(m, "validation"), text)
                fits, scores = forecasts.select(data, valtime)
                print("development forecast fixture", scores["selected"])
                assert all(torch.isfinite(v).all() for v in fits.values())
                power()
            report[m] = dict(
                families=len(group),
                primary_cells=total,
                independent_primary_max_error=maxerr,
                eligible=eligible,
                maximum_probability_identity_error=masserr,
                minimum_prefix_residual=minbin,
            )
    put(
        OUT
        / ("independent_verification.json" if split == "evaluation" else "development_contracts.json"),
        {"device": device["device"], "models": report},
    )
    print(report)
