"""Secondary identity permutations, decoder transfer, material sensitivity and common-lag comparisons."""

from .common import *
from .design import CFG, PRIMARY
from .decoding import unit, evaluate
from .cohort import Family
from .inference import summary, exact


def run(args, device):
    from .secondary import votes

    judged, _ = votes()
    fs = read(DATA / "families.json")[16:]
    cal = read(OUT / "calibration/fit.json")
    features = load_arrays(OUT / "text/features.npz")
    result = {}
    rows = read_rows(OUT / "tables/families.csv")
    for m in ("qwen", "phi"):
        fam = [x for x in rows if x["model"] == m and x["natural"] == "True"]
        n = len(fam)
        cases = []
        for f in fs:
            g = Family(m, f)
            if not g.eligible():
                continue
            p = g.get()
            d = upper(rdm(p))
            perm = torch.randperm(4, device=GPU, generator=rng(344 + f["index"]))
            relabel = upper(rdm(p[1][perm]))
            score = evaluate(p[0], p[1][perm], 556 + f["index"], cal[m]["temperature"])
            cases.append(
                [float(corr(d[0], relabel)), score["D1"], score["D2"], score["D3"]]
            )
        z = tensor(cases)
        row = dict(
            permuted_geometry=summary(z[:, 0]),
            permuted_D1=summary(z[:, 1]),
            permuted_D2=summary(z[:, 2]),
            permuted_D3=summary(z[:, 3]),
        )
        for col in ("topic_similarity", "min_confidence", "largest_share", "TV"):
            x = tensor([float(r[col]) for r in fam])
            y = tensor([float(r["margin"]) for r in fam])
            row[col + "_margin_corr"] = float(corr(x, y))
        err = cal[m]["precision"]
        ms = tensor([float(x["margin"]) for x in fam])
        rho = tensor([float(x["rdm_r"]) for x in fam])
        row["precision_sensitivity"] = dict(
            positive_after_subtracting_error=int((ms > err["margin_error"]).sum()),
            ambiguous=int((ms.abs() <= err["margin_error"]).sum()),
            rdm_positive_above_error=int((rho > err["rho_error"]).sum()),
        )
        match = read(OUT / "tables/matches.json")
        temporal = [x for x in match if x["model"] == m and x["kind"] == "lag"]
        common = [
            f["id"]
            for f in fs[: CFG["temporal_families"]]
            if all(x["natural"] for x in temporal if x["family"] == f["id"])
        ]
        row["lag_complete_ids"] = common
        row["lag_complete"] = {
            str(lag): {
                k: summary(
                    [
                        x[k]
                        for x in temporal
                        if x["lag"] == lag and x["family"] in common
                    ]
                )
                for k in ("binary", "D2", "D3", "geometry_r", "TV")
            }
            for lag in CFG["lags"]
        }
        if common:
            a = tensor(
                [
                    [
                        next(
                            x["TV"]
                            for x in temporal
                            if x["lag"] == t and x["family"] == f
                        )
                        for t in CFG["lags"]
                    ]
                    for f in common
                ]
            )
            # Same families at the two endpoints disentangle changes in cohort membership from change with lag.
            by_cell = {(x["family"], x["lag"]): x for x in temporal}
            row["lag_64_minus_0"] = {
                key: summary([by_cell[f, 64][key] - by_cell[f, 0][key] for f in common])
                for key in ("binary", "D1", "D2", "D3", "geometry_r", "TV")
            }
            row["lag_8_minus_0"] = {
                key: summary([by_cell[f, 8][key] - by_cell[f, 0][key] for f in common])
                for key in ("binary", "D1", "D2", "D3", "geometry_r", "TV")
            }
            # Falsifiable single-exponential approximation. Estimate only if medians are positive and monotone.
            med = a.median(0).values
            row["monotone_displacement"] = bool((med.diff() <= 0).all())
            if row["monotone_displacement"] and (med > 0).all():
                t = tensor(CFG["lags"])
                X = torch.stack([torch.ones_like(t), t], 1)
                coef = torch.linalg.lstsq(X, med.log()).solution
                residual = med.log() - X @ coef
                r2 = (
                    1
                    - residual.square().sum()
                    / (med.log() - med.log().mean()).square().sum()
                )
                row["decay_fit"] = dict(
                    descriptive_r2=float(r2),
                    half_life_turns=float(-tensor(2.0).log() / coef[1])
                    if r2 > 0.9 and coef[1] < 0
                    else None,
                )
        result[m] = row
    put(OUT / "control_checks.json", result)
