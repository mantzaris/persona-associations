"""Report the observed throughput, logical storage and training-size comparisons."""
import csv

from phase7_report import *


def transfer_scales(cohort):
    """Expose calibration applied inside target-model maps as well as the outer score multiplier."""
    books = read("observers")["models"]
    diagnostics = []
    for result in read("transfer_" + cohort)["rows"]:
        target = result["target"]
        regime = result["regime"]
        method = result["method"]
        internal_scale = 1.0
        if regime in ("target_trained_cross_model", "target_trained_within_model"):
            group = method.removesuffix("_endpoint_disjoint")
            spec = books[target]
            internal_scale = spec["fits"][spec["choices"][group]]["scale"]
        diagnostics.append(dict(
            cohort=cohort, direction_source=result["source"],
            observed_subject=target if regime in ("target_model", "target_model_fit", "target_trained_within_model") else result["source"],
            scored_subject=target, regime=regime, method=method, n=result["n"],
            fitted_operator_scale=internal_scale, additional_scoring_scale=result["scale"],
            effective_scale=internal_scale * result["scale"], prediction_energy=result["energy"],
            tie_tolerance=result["tolerance"], numerical_ties=result["ties"],
            conditional_accuracy=result["conditional"], unconditional_accuracy=result["accuracy"]["mean"],
            mean_cosine=result["cosine"]["mean"], mean_squared_error=result["mse"],
        ))
    path = out / "tables" / ("transfer_diagnostics_" + cohort + ".csv")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(diagnostics)


def run():
    for cohort in ("archive", "fresh"):
        transfer_scales(cohort)
    costs=read("storage");rows=[]
    labels={"full_sqrt":"Full square","co_dc":"Co-block","propensity_block":"Propensity block","mixed":"Mixed","pca":"PCA","nmf":"NMF","random_projection":"Random projection"}
    for k,l in labels.items():
        c=next(v for v in costs["accounting"] if v["model"]=="qwen" and v["method"]==k and v["k"]==(64 if k=="full_sqrt" else 8))
        ms=[next(v["ms_per_history_median"] for v in costs["timings"] if v["method"]==k and v["model"]==m) for m in mods]
        rows.append([l,f"{c['dynamic_bytes']:,}",f"{c['shared_bytes']:,}",*[f'{v:.4f}' for v in ms]])
    put("costs",para(table(["Representation","Bytes/history","Shared bytes","Qwen ms/history","Phi ms/history"],rows,"Yrrrr"),
        "Timing uses double-precision encoding on the external Ada, 64 already measured histories per batch, 24 timed repeats. Inference, basis training and storage I/O are excluded. Dense random and learned bases are charged at explicit storage cost. Seed-only regeneration would trade storage for compute. Packed hard labels are charged at three bits per word per axis at eight groups."))
    budget=read("bitmatched_fresh")["models"]
    equal=[]
    for m in mods:
        a=budget[m]
        word=a["methods"]["word_coordinate"]
        block=a["methods"]["co_dc_8"]
        delta=a["coordinate_minus_coblock_accuracy"]
        equal.append([names[m],a["evaluated_families"],pct(word["accuracy"]),pct(block["accuracy"]),ci(delta,pp)])
    put("bitmatched",para(table(["Model","Families","Word selector","Eight roles","Word minus role, pp"],equal,"Yrrrr"),
        "Each estimate uses an independent wording of each fresh family. The interval is a paired whole-family 95\\% bootstrap interval. This exploratory comparison was specified during acquisition, before the prospective endpoints were scored."))
    sv=read("svd_cost_fresh")["rows"];rr=[]
    for m in mods:
        for r in (1,2,4,8):
            v=next(x for x in sv if x["model"]==m and x["lane"]=="same_cues" and x["rank"]==r)
            rr.append([names[m],r,v["dynamic_entries"],pct(v["accuracy"]),val(v["decoder_bits"])])
    put("dynamic_svd",table(["Model","Per-history SVD rank","Stored entries","Same-cue accuracy","Decoder bits"],rr,"Yrrrr"))
