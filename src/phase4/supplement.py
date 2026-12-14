"""Secondary scientific summaries and case selection from released observations."""

from .common import *
from .cohort import Family, time_data, history_features
from .study import MODELS, getgroup
from .design import assignment, turns, LAGS
from .theory import measures, topk, compatible_strength
from .statistics import stat, coarsen, corr
from phase3.material import canonical


def sampling(m, panel):
    legacy = read(PRIOR / f"events_{m}.json")["events"]
    legacy.update(read(PRIOR / "dictionary_mass" / m / "additional_events.json"))
    legacy.update(read(OUT / f"event_delta_{m}.json")["additions_or_changes"])
    union = set(read(PRIOR / "vocabulary.json")["union"])
    organic = {tuple(seq) for w in union for seq in legacy[w]}
    per = {c: {tuple(s) for w in ws for s in legacy[w]} for c, ws in panel["words"].items()}
    rows = []
    for f in families("evaluation", m)[:8]:
        g = Family(m, f)
        record = read(OUT / "sampling" / m / (f["id"] + ".json"))
        hits = []
        probs = []
        wide = []
        legible = []
        terminal = []
        natural = []
        for d in record["records"]:
            c = d["cue"]
            seq = tuple(d["ids"])
            ic = CFG["core"].index(c)
            hits.append(seq in per[c])
            probs.append(g.get(d["arm"], d["r"])[ic].sum())
            wide.append(seq in organic)
            legible.append(canonical(d["text"]) in union)
            terminal.append(d["stop"])
            natural.append(g.meta["rows"][g.ix(d["arm"], d["r"])]["factual"]["exact"])
        observed = tensor(hits).mean()
        pred = torch.stack(probs).mean()
        mask = tensor(natural, torch.bool)
        gap = tensor(hits) - torch.stack(probs)
        rows.append(
            dict(
                model=m,
                family=f["id"],
                draws=len(hits),
                natural_draws=int(mask.sum()),
                natural_gap=float(gap[mask].mean()) if mask.any() else None,
                panel_hit=float(observed),
                panel_pred=float(pred),
                hit_minus_pred=float(observed - pred),
                organic_exact=float(tensor(wide).mean()),
                organic_lexical=float(tensor(legible).mean()),
                terminated=float(tensor(terminal).mean()),
            )
        )
    return rows


def coverage(m, panel):
    rows = []
    pairs = []
    for f in families("evaluation", m)[:2]:
        fulls = []
        full_bins = []
        for arm in ("AB", "BA"):
            p = OUT / "dictionary_recheck" / m / (f["id"] + "_" + arm)
            rec = read(p.with_suffix(".json"))
            a = load_arrays(p.with_suffix(".npz"))
            fulls.append(a["full"])
            full_bins.append(a["full_bins"])
            for j, c in enumerate(rec["cues"]):
                x = a[f"c{j}"]
                orig = rec["words"][j]
                k = len(panel["words"][c])
                fixed, opened = topk(x, 1)
                row = dict(
                    model=m,
                    family=f["id"],
                    arm=arm,
                    cue=c,
                    natural_anchor=rec["factual"]["exact"],
                    initial_k=k,
                    scored_k=len(x),
                    initial_mass=float(x[:k].sum()),
                    adaptive_mass=float(x.sum()),
                    residual=float(1 - x.sum()),
                    leader=orig[int(x.argmax())],
                    fixed_leader=bool(fixed),
                    open_leader=bool(opened),
                    budgets=rec["budgets"][j],
                )
                if c in rec["full_cues"]:
                    z = a["full"][rec["full_cues"].index(c)]
                    t = rec["full_terms"]
                    specific = panel["details"][c]["model_specific"].get(m, [])
                    row.update(
                        full_mass=float(z.sum()),
                        full_leader=t[int(z.argmax())],
                        full_top1_certified=bool(topk(z, 1)[0]),
                        full_top3_certified=bool(topk(z, 3)[0]),
                        model_specific_mass_on_original=float(
                            z[[t.index(w) for w in specific if w in t]].sum()
                        )
                        if specific
                        else None,
                    )
                rows.append(row)
        for j, c in enumerate(rec["full_cues"]):
            a, b = fulls[0][j], fulls[1][j]
            z = measures(a, b, full_bins[0][j], full_bins[1][j])
            pairs.append(dict(model=m, family=f["id"], cue=c, **{k: float(v) for k, v in z.items()}))
    return rows, pairs


def access(m):
    if m == "nemo":
        return []
    out = []
    for f in families("evaluation", m)[:8]:
        st = OUT / "access" / m / f["id"]
        if not st.with_suffix(".json").exists():
            continue
        meta = read(st.with_suffix(".json"))
        x = load_arrays(st.with_suffix(".npz"))
        full = x["full_p"]
        displacement = full[0] - full[1]
        full_exact = all(row["answer"]["exact"] for row in meta["rows"] if row["method"] == "full")
        for k in (
            "full",
            "remove",
            "neutral_replace",
            "suffix_only",
            "probe_only",
            "both",
            "equal_early_probe",
            "unrelated_probe",
        ):
            a, b = x[k + "_p"]
            z = measures(a, b, x[k + "_bins"][0], x[k + "_bins"][1])
            factual = all(r["answer"]["exact"] for r in meta["rows"] if r["method"] == k)
            out.append(
                dict(
                    model=m,
                    family=f["id"],
                    method=k,
                    valid=meta.get("instrument_valid", True),
                    exact=factual,
                    paired_natural=full_exact and factual,
                    tv=float(z["tv"].mean()),
                    R=float(z["R"].mean()),
                    scale_along_full=float(
                        ((a - b) * displacement).sum() / displacement.square().sum().clamp_min(1e-15)
                    ),
                    key_count=next(r["key_count"] for r in meta["rows"] if r["method"] == k),
                    matched_count=meta["matched_placebo_size"],
                )
            )
        for k in ("identity", "donor", "random", "control_position"):
            arm = x["patch_" + k]
            donor = full.flip(0)
            benefit = (measures(full, donor)["tv"] - measures(arm, donor)["tv"]).mean()
            out.append(
                dict(
                    model=m,
                    family=f["id"],
                    method="patch_" + k,
                    valid=meta.get("instrument_valid", True),
                    exact=full_exact,
                    paired_natural=full_exact,
                    gain_toward_donor=float(benefit),
                    patch_layer=meta["patches"][0]["layer"],
                )
            )
    return out


def examples(panel, cal):
    groups = [
        ["banana", "fruit", "key", "lock"],
        ["piano", "music"],
        ["river", "trust"],
        ["chef", "kitchen", "memory", "uncertainty"],
    ]
    cases = []
    candidates = []
    for m in MODELS:
        for i, f in enumerate(families("evaluation", m)):
            if i < 4:
                measurements = []
                greedy = []
                answers = []
                exact = []
                for r in (0, 1):
                    for arm in ("AB", "BA"):
                        path = OUT / "examples" / m / f"{f['id']}_{r}_{arm}"
                        meta = read(path.with_suffix(".json"))
                        measurements.append(load_arrays(path.with_suffix(".npz"))["p"])
                        greedy.append(meta["greedy"])
                        answers.append(meta["factual"]["text"])
                        exact.append(meta["factual"]["exact"])
                vals = torch.stack(measurements)
                for c in groups[i]:
                    j = CFG["extended"].index(c)
                    ws = panel["words"][c]
                    pv = vals[:, j, : len(ws)]
                    w = int(pv.mean(0).argmax())
                    cases.append(
                        dict(
                            model=m,
                            family=f["id"],
                            cue=c,
                            target=ws[w],
                            selection="prospectively assigned family and cue, leading four-cell mean",
                            cells=pv[:, w].tolist(),
                            mass=pv.sum(1).tolist(),
                            greedy=[v[j]["text"] for v in greedy],
                            answers=answers,
                            natural_anchor=exact,
                            error=cal[m]["precision"]["per_edge_max"],
                        )
                    )
            if m == "nemo":
                continue
            g = Family(m, f)
            if not g.eligible():
                continue
            vals = torch.stack([g.get(a, r) for r in (0, 1) for a in ("AB", "BA")])
            for j, c in enumerate(CFG["core"]):
                ws = panel["words"][c]
                p = vals[:, j, : len(ws)]
                for w in (p.mean(0) >= 0.05).nonzero().flatten().tolist():
                    d = p[[0, 2], w] - p[[1, 3], w]
                    data = dict(
                        model=m,
                        family=f["id"],
                        cue=c,
                        target=ws[w],
                        cells=p[:, w].tolist(),
                        mass=p.sum(1).tolist(),
                        error=cal[m]["precision"]["per_edge_max"],
                    )
                    candidates.append((data, d))
    dd = torch.stack([d for _, d in candidates])
    sign = dd.prod(1)
    minimum = dd.abs().amin(1)
    maximum = dd.abs().amax(1)
    for label, score in (
        ("post hoc concordant", minimum.masked_fill(sign <= 0, -torch.inf)),
        ("post hoc discordant", minimum.masked_fill(sign >= 0, -torch.inf)),
        ("post hoc negligible", -maximum),
    ):
        if score.isfinite().any():
            cases.append(dict(**candidates[int(score.argmax())][0], selection=label))
    return cases


def compute():
    result = read(OUT / "findings.json")
    panel = read(OUT / "panel.json")
    cal = read(OUT / "calibration.json")["models"]
    all_sampling = []
    all_coverage = []
    full = []
    interventions = []
    structure = []
    summary = {}
    text = history_features()
    for m in MODELS:
        s = sampling(m, panel)
        c, b = coverage(m, panel)
        mech = access(m)
        all_sampling += s
        all_coverage += c
        full += b
        interventions += mech
        timing = [r for r in read_rows(OUT / "temporal_estimates.csv") if r["model"] == m]
        controls = [r for r in read_rows(OUT / "exposure_controls.csv") if r["model"] == m]
        data = {}
        for k in ("shortAB", "repeatAB", "cycleAB", "long", "related"):
            dif = []
            for rr in controls:
                if not rr.get(k):
                    continue
                v = next(v for v in timing if v["family"] == rr["family"] and v["lag"] == "8")
                dif.append(float(rr[k]) - float(v["tv"]))
            data[k] = stat(dif)
        tdata = time_data(getgroup(m, "evaluation"), text)
        variance = {}
        if tdata is not None:
            v = load_arrays(OUT / "fits" / (m + ".npz"))
            yy = tdata["y"]
            for n in (2, 4, 8):
                zz = yy @ v[f"V{n}"].T
                variance[str(n)] = float(zz.square().sum() / yy.square().sum().clamp_min(1e-15))
        am = {}
        for method in dict.fromkeys(r["method"] for r in mech):
            eligible = [z for z in mech if z["method"] == method and z["valid"]]
            col = "gain_toward_donor" if method.startswith("patch_") else "tv"
            natural = [z for z in eligible if z["paired_natural"]]
            am[method] = stat([z[col] for z in natural])
            am[method]["all_valid_supplied"] = stat([z[col] for z in eligible])
            if col == "tv":
                baseline = {r["family"]: r["tv"] for r in mech if r["method"] == "full" and r["valid"]}
                am[method]["full_minus_method"] = stat(
                    [baseline[z["family"]] - z["tv"] for z in natural]
                )
                am[method]["natural_exact_families"] = sum(r["exact"] for r in eligible)
        paired = {}
        for a, b, field in (
            ("unrelated_probe", "equal_early_probe", "tv"),
            ("probe_only", "both", "tv"),
            ("suffix_only", "both", "tv"),
            ("patch_donor", "patch_random", "gain_toward_donor"),
            ("patch_donor", "patch_identity", "gain_toward_donor"),
        ):
            x = {
                r["family"]: r[field]
                for r in mech
                if r["method"] == a and r["valid"] and r["paired_natural"]
            }
            y = {
                r["family"]: r[field]
                for r in mech
                if r["method"] == b and r["valid"] and r["paired_natural"]
            }
            paired[a + "_minus_" + b] = stat([x[i] - y[i] for i in sorted(x.keys() & y.keys())])
        covexact = [z for z in c if "full_mass" in z]
        t0 = tensor([z["initial_mass"] for z in c])
        ad = tensor([z["adaptive_mass"] for z in c])
        summary[m] = dict(
            temporal_minus_standard=data,
            projected_heldout_energy=variance,
            access=am,
            paired_access=paired,
            sampling_natural_gap=stat([r["natural_gap"] for r in s if r["natural_gap"] is not None]),
            sampling_natural_draws=sum(r["natural_draws"] for r in s),
            sampling={
                k: stat([r[k] for r in s])
                for k in (
                    "panel_hit",
                    "panel_pred",
                    "hit_minus_pred",
                    "organic_exact",
                    "organic_lexical",
                    "terminated",
                )
            },
            coverage=dict(
                rows=len(c),
                mean_initial=float(t0.mean()),
                mean_adaptive=float(ad.mean()),
                mean_words=float(tensor([z["scored_k"] for z in c]).mean()),
                fraction_above_target=float((ad >= 0.8).double().mean()),
                full_rows=len(covexact),
                full_mass_mean=float(tensor([z["full_mass"] for z in covexact]).mean()),
                full_top1=sum(z["full_top1_certified"] for z in covexact),
                full_top3=sum(z["full_top3_certified"] for z in covexact),
            ),
        )
    write_rows(OUT / "sampling_families.csv", all_sampling)
    put(OUT / "adaptive_coverage.json", all_coverage)
    write_rows(OUT / "full_dictionary_pairs.csv", full)
    if interventions:
        write_rows(OUT / "access_estimates.csv", interventions)
    cases = examples(panel, cal)
    put(OUT / "cases.json", cases)
    put(OUT / "secondary_findings.json", summary)
    return summary
