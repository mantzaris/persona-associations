"""Secondary checks of denominators, controls, numerical conservation and cross-model generalization."""

import csv
import gzip
from .common import *
from .study import getgroup, MODELS
from .statistics import stat, corr, cosine
from .theory import measures
from .design import LAGS


def extended_diagnostics(result, cal, diag):
    panel = read(OUT / "panel.json")["words"]
    heldout = {(r["model"], r["family"]): r for r in read_rows(OUT / "family_estimates.csv")}
    exclusions = []
    rows = []
    context = []
    laws = []
    dictionary_audit = []
    exposures = []
    profile = []
    for m in MODELS:
        eps = cal[m]["precision"]["per_edge_max"]
        margin_errors = []
        time_rows = []
        alternate = {"anchor": [], "probe": []}
        for g in getgroup(m, "evaluation"):
            for row in g.meta["rows"]:
                if not row["factual"]["exact"]:
                    exclusions.append(
                        dict(
                            model=m,
                            family=g.f["id"],
                            **{k: row[k] for k in ("arm", "r", "lag", "anchor", "prompt", "suffix")},
                            generated=row["factual"]["text"],
                            generated_ids=row["factual"]["ids"],
                            expected_ids=row["factual"]["expected"],
                            terminated=row["factual"]["stopped"],
                        )
                    )
            if not g.eligible():
                continue
            root_changes = []
            for r in (0, 1):
                a, b = (g.get(arm, r) for arm in ("AB", "BA"))
                full_a = torch.cat((a, 1 - a.sum(1, keepdim=True)), 1).sqrt()
                full_b = torch.cat((b, 1 - b.sum(1, keepdim=True)), 1).sqrt()
                root_changes.append(full_a - full_b)
                ma = a.sum(1)
                mb = b.sum(1)
                cond = a / ma[:, None].clamp_min(1e-15) - b / mb[:, None].clamp_min(1e-15)
                diff = a - b
                proper = torch.zeros_like(a, dtype=torch.bool)
                for i, c in enumerate(CFG["core"]):
                    proper[i, : len(panel[c])] = True
                keep = (diff.abs() > 2 * eps) & proper
                for j, c in enumerate(CFG["core"]):
                    n = len(panel[c])
                    k = keep[j, :n]
                    x = diff[j, :n]
                    rows.append(
                        dict(
                            model=m,
                            family=g.f["id"],
                            wording=r,
                            cue=c,
                            mass_AB=float(ma[j]),
                            mass_BA=float(mb[j]),
                            R=float(torch.minimum(x.clamp_min(0).sum(), (-x).clamp_min(0).sum())),
                            named_edges=n,
                            above_edge_error=int(k.sum()),
                            conditional_reversals=int(((x * cond[j, :n] < 0) & k).sum()),
                            conditional_TV=float(0.5 * cond[j, :n].abs().sum()),
                        )
                    )

            direct_margin = (root_changes[0] * root_changes[1]).sum(-1).mean()
            margin_errors.append((direct_margin - float(heldout[m, g.f["id"]]["matching_margin"])).abs())
            for kind, ai, pr in (("anchor", 1 - g.ai, g.pr), ("probe", g.ai, 1 - g.pr)):
                if ("AB", 0, 8, ai, pr, "standard") in g.lookup and g.good(
                    ("AB", "BA"), 0, ai=ai, pr=pr
                ):
                    base = g.get("AB") - g.get("BA")
                    test = g.get("AB", ai=ai, pr=pr) - g.get("BA", ai=ai, pr=pr)
                    alternate[kind].append(float(cosine(base, test)))

            def tv(arm, other, lag=8, otherlag=8):
                return float(measures(g.get(arm, lag=lag), g.get(other, lag=otherlag))["tv"].mean())

            context.append(
                dict(
                    model=m,
                    family=g.f["id"],
                    AB_vs_empty=tv("AB", "empty", otherlag=0),
                    neutral_vs_empty=tv("neutral", "empty", otherlag=0),
                    AB_vs_neutral=tv("AB", "neutral"),
                    A_only_vs_B_only=tv("aloneA", "aloneB"),
                    A_only_vs_reordered_A=tv("aloneA", "sameA"),
                    pure_AB_vs_pure_BA=tv("pureAB", "pureBA"),
                    AB_vs_random=tv("AB", "random"),
                )
            )
            if ("AB", 0, 64, g.ai, g.pr, "standard") in g.lookup:
                for name in ("short", "repeat", "cycle", "standard"):
                    arms = ("AB", "BA") if name == "standard" else (name + "AB", name + "BA")
                    base = g.get("AB") - g.get("BA")
                    change = g.get(arms[0]) - g.get(arms[1])
                    cos = (base.flatten() @ change.flatten()) / (base.norm() * change.norm()).clamp_min(
                        1e-15
                    )
                    exposures.append(
                        dict(
                            model=m,
                            family=g.f["id"],
                            schedule=name,
                            aligned_cosine=float(cos),
                            gain_along_standard=float(
                                (base * change).sum() / base.square().sum().clamp_min(1e-15)
                            ),
                        )
                    )
                for lag in LAGS:
                    row = g.meta["rows"][g.ix("AB", lag=lag)]
                    time_rows.append(
                        dict(lag=lag, tokens=row["neutral_tokens"], position=row["answer_offset"])
                    )
        ff = result[m]["forecasts"][m]
        vl = cal[m]["forecast"]["validation_checkpoint"]
        for k, loss in ff["losses"].items():
            if not k.startswith("checkpoint_damp_"):
                continue
            method = k.removeprefix("checkpoint_")
            profile.append(
                dict(
                    model=m,
                    method=method,
                    validation_MSE=vl[method],
                    heldout_MSE=loss["mean"],
                    lower=loss["lo"],
                    upper=loss["hi"],
                    families=loss["n"],
                )
            )
        with gzip.open(OUT / "forecast_errors.csv.gz", "rt") as stream:
            errors = [r for r in csv.DictReader(stream) if r["model"] == r["fit_source"] == m]
        best = min((k for k in vl if k.startswith("damp_exp_")), key=vl.get)
        reference = tensor([float(r["checkpoint_" + best]) for r in errors])
        profile_diffs = {}
        for k in vl:
            if k.startswith("damp_exp_"):
                candidate = tensor([float(r["checkpoint_" + k]) for r in errors])
                profile_diffs[k] = stat(candidate - reference)
        diag[m]["exponential_profile"] = dict(
            validation_selected=best,
            heldout_difference_from_selected=profile_diffs,
            intervals_containing_zero=[k for k, v in profile_diffs.items() if v["lo"] <= 0 <= v["hi"]],
        )
        rr = [z for z in exposures if z["model"] == m]
        diag[m]["exposure_direction"] = {
            k: stat([z["aligned_cosine"] for z in rr if z["schedule"] == k])
            for k in ("short", "repeat", "cycle")
        }
        diag[m]["matching_polarization_max_error"] = float(torch.stack(margin_errors).max())
        assert diag[m]["matching_polarization_max_error"] < 2e-12
        diag[m]["alternate_natural_cosine"] = {k: stat(v) for k, v in alternate.items()}
        diag[m]["context_controls"] = {
            k: stat([v[k] for v in context if v["model"] == m])
            for k in context[-1]
            if k not in ("model", "family")
        }
        rz = [v for v in rows if v["model"] == m]
        diag[m]["denominator"] = dict(
            above_error=sum(z["above_edge_error"] for z in rz),
            sign_reversed=sum(z["conditional_reversals"] for z in rz),
            eligible_cue_comparisons=len(rz),
            two_sided=sum(z["R"] > 2 * eps for z in rz),
        )
        # Limits come from the three pinned native checkpoint configs.
        diag[m]["native_position_capacity"] = {"qwen": 32768, "phi": 131072, "nemo": 131072}[m]
        diag[m]["largest_factual_answer_offset"] = max(z["position"] for z in time_rows)
        diag[m]["token_range"] = {
            str(l): [
                min(z["tokens"] for z in time_rows if z["lag"] == l),
                max(z["tokens"] for z in time_rows if z["lag"] == l),
            ]
            for l in LAGS
        }
        # Each raw probability vector is validated at its native menu width.
        for directory in ("squares", "examples", "coverage", "dictionary_recheck", "access"):
            for p in sorted((OUT / directory / m).glob("*.npz")):
                a = load_arrays(p)
                for k, v in a.items():
                    if directory in ("coverage", "dictionary_recheck"):
                        prob = k == "full" or k.startswith("c") and k[1:].isdigit()
                    else:
                        prob = k == "p" or k.endswith("_p") or k.startswith("patch_")
                    if not prob:
                        continue
                    mass = v.sum(-1)
                    mx = float(mass.max())
                    mn = float(v.min())
                    tol = 2e-5 if directory == "coverage" else 2e-12
                    assert mx <= 1 + tol and mn >= 0 and torch.isfinite(v).all(), (p, k, mx, mn)
                    pref = a.get(k[:-1] + "bins" if k != "p" else "bins")
                    if directory == "dictionary_recheck":
                        if k == "full":
                            pref = a["full_bins"]
                        else:
                            j = k[1:]
                            pref = a["root" + j] - a["parts" + j].sum(0)
                        assert pref.min() >= -3e-12
                    err = float((mass + pref.sum(-1) - 1).abs().max()) if pref is not None else None
                    if err is not None:
                        assert err < 3e-12
                    laws.append(
                        dict(
                            model=m,
                            file=str(p.relative_to(OUT)),
                            field=k,
                            rows=mass.numel(),
                            min_named=float(mass.min()),
                            max_named=mx,
                            max_accounting_error=err,
                        )
                    )
        rr = [z for z in laws if z["model"] == m]
        diag[m]["secondary_laws"] = dict(
            vectors=sum(z["rows"] for z in rr),
            max_mass=max(z["max_named"] for z in rr),
            max_accounting_error=max(z["max_accounting_error"] or 0 for z in rr),
        )
        for path in sorted((OUT / "dictionary_recheck" / m).glob("*.npz")):
            a = load_arrays(path)
            meta = read(path.with_suffix(".json"))
            original_path = OUT / "coverage" / m / path.name
            old = load_arrays(original_path)["full"] if original_path.is_file() else a["legacy_full"]
            for j, cue in enumerate(meta["full_cues"]):
                new = a["full"][j]
                oldmass = float(old[j].sum())
                tail = a["full_bins"][j]
                assert abs(float(new.sum() + tail.sum()) - 1) < 3e-12
                dictionary_audit.append(
                    dict(
                        model=m,
                        family=meta["family"],
                        arm=meta["arm"],
                        cue=cue,
                        legacy_mass=oldmass,
                        failed_registered_mass_gate=oldmass > 1 + 2e-5,
                        shared_mass=float(new.sum()),
                        shared_residual=float(tail.sum()),
                        raw_max_word_discrepancy=float((old[j] - new).abs().max()),
                        independent_fixed_menu_max_error=meta["independent_menu_max_error"][
                            meta["cues"].index(cue)
                        ],
                    )
                )
        coverage = [
            r for r in read(OUT / "adaptive_coverage.json") if r["model"] == m and "full_mass" in r
        ]
        diag[m]["equal_budget_dictionary_audit"] = {}
        for c in ("key", "chef"):
            rr = [r for r in coverage if r["cue"] == c]
            if m == "nemo":
                continue
            fullmass = []
            shared = []
            num = []
            for r in rr:
                path = OUT / "dictionary_recheck" / m / (r["family"] + "_" + r["arm"])
                meta = read(path.with_suffix(".json"))
                v = load_arrays(path.with_suffix(".npz"))["full"][meta["full_cues"].index(c)]
                terms = meta["full_terms"]
                det = read(OUT / "panel.json")["details"][c]
                own = [w for w in det["model_specific"][m] if w in terms]
                com = [w for w in det["shared_ranking"] if w in terms]
                k = min(16, len(own), len(com))
                fullmass.append(v[[terms.index(w) for w in own[:k]]].sum())
                shared.append(v[[terms.index(w) for w in com[:k]]].sum())
                num.append(k)
            diag[m]["equal_budget_dictionary_audit"][c] = dict(
                budget=num[0],
                mean_own=float(torch.stack(fullmass).mean()),
                mean_common=float(torch.stack(shared).mean()),
                cells=len(rr),
            )
    write_rows(OUT / "factual_exclusions.csv", exclusions)
    write_rows(OUT / "exposure_directions.csv", exposures)
    write_rows(OUT / "temporal_model_profiles.csv", profile)
    write_rows(OUT / "conditional_probabilities.csv", rows)
    write_rows(OUT / "history_controls.csv", context)
    write_rows(OUT / "secondary_probability_audit.csv", laws)
    write_rows(OUT / "dictionary_method_audit.csv", dictionary_audit)
    family_rows = read_rows(OUT / "family_estimates.csv")
    literary = {"F13", "F17", "F21", "F25"}
    for m in MODELS:
        eligible = [z for z in family_rows if z["model"] == m and z["eligible"] == "True"]
        strata = {
            "ordinary_authored_pairs": [z for z in eligible if z["family"] not in literary],
            "literary_in_first_wording": [z for z in eligible if z["family"] in literary],
        }
        for key in (0, 1):
            strata["anchor" + str(key)] = [z for z in eligible if int(z["family"][1:]) % 2 == key]
            strata["prompt" + str(key)] = [z for z in eligible if int(z["family"][1:]) // 2 % 2 == key]
        diag[m]["material_sensitivity"] = {
            k: {
                metric: stat([float(z[metric]) for z in items])
                for metric in ("excess", "matching_margin", "correct")
            }
            for k, items in strata.items()
        }
    paired = {}
    for m in ("phi", "nemo"):
        d = {z["family"]: z for z in family_rows if z["model"] == "qwen" and z["eligible"] == "True"}
        e = {z["family"]: z for z in family_rows if z["model"] == m and z["eligible"] == "True"}
        ids = sorted(d.keys() & e.keys())
        pair = {}
        for k in ("excess", "matching_margin", "block_tv"):
            x = tensor([float(d[f][k]) for f in ids])
            y = tensor([float(e[f][k]) for f in ids])
            pair[k] = dict(
                pearson=float(corr(x, y)),
                paired_difference=stat(x - y),
                sign_agreement=float((x.sign() == y.sign()).double().mean()),
            )
        paired["qwen_" + m] = dict(n=len(ids), metrics=pair)
    put(OUT / "architecture_pairs.json", paired)
