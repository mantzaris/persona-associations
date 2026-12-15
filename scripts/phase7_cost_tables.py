"""Report the observed throughput, logical storage and training-size comparisons."""
from phase7_report import *
def run():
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
