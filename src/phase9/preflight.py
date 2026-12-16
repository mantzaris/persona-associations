"""Record actual pre-observation calibration, design balance and separate power assumptions."""
from .common import *

def run(args,device):
    design=read(OUT/"design.json");material=read(OUT/"materials.json");power=read(OUT/"secondary_power.json")
    repeat={};times={};size_=[]
    for m in MODELS:
        rows=[read(OUT/"core"/m/(f+".json")) for f in design["pilot"]]
        assert len(rows)==8 and not set(design["assigned"])&{v["family"] for v in rows}
        times[m]={str(k):float(tensor([v["seconds"] for v in rows if v["full"]==k]).median()) for k in (False,True)}
        size_.append(sum((OUT/"core"/m/(v["family"]+".npz")).stat().st_size for v in rows))
        p=read(OUT/"precision"/(m+".json"));repeat[m]={k:p[k] for k in ("graph_cosine_error","secondary_tolerance","packing_and_direct")}
    costs=material["balance"].values();ranges=tensor([r for v in costs for r in v["chosen_token_ranges"]])
    pred_hours=sum((960*v["False"]+192*v["True"])/3600 for v in times.values())
    tabledata=[dict(cohort=int(key),hypothesis=name,shift=r["shift_each_component"],power=r["power"],eligible_fraction=entry["retention"]) for key,tests in power["inputs"].items() for name,entry in tests.items() for r in entry["alternatives"]]
    table("secondary_power",tabledata)
    vals=dict(device=device,pilot_seconds=times,estimated_core_hours=pred_hours,pilot_numeric=repeat,median_quartet_token_ranges=ranges.quantile(.5,dim=0).tolist(),
        max_quartet_token_ranges=ranges.max(0).values.tolist(),average_matched_cost=float(tensor([v["min"] for v in costs]).mean()),
        average_random_partition_cost=float(tensor([v["average_possible"] for v in costs]).mean()),pilot_compressed_bytes=sum(size_),
        representatives=design["full"][:1],registered_families=len(design["assigned"]),separate_pilots=len(design["pilot"]))
    import re
    cjk=re.compile(r"[\u3400-\u9fff]")
    marked={};count=0
    for f in read(DATA/"matched.json"):
        turns=[turn for wording in f["versions"] for side in wording for turn in side]
        mixed=sum(bool(cjk.search(" ".join(turn["qa"]))) for turn in turns)
        fallback=sum(bool(turn["format_fallback"]) for turn in turns)
        if mixed or fallback:marked[f["id"]]=dict(CJK_turns=mixed,transcribed_turns=fallback)
        count+=len(turns)
    vals["text_audit"]=dict(turns=count,marked=marked,definition="A Unicode CJK ideograph or an author-format transcription flag in a used exchange. A restricted exploratory estimate drops each entire marked quartet.")
    put(OUT/"preflight.json",vals)
    lines=["# Phase 9 pre-observation calibration addendum","","This addendum records completed pilot, calibration and planning measurements before the independent cohort opened. The main protocol defines all tests.","",
        "## Separate historical operating characteristics","",
        "Each row gives approximate power at the most stringent Holm threshold of .05/3. A residual shift applies simultaneously against every comparator. Template shifts are in normalized bilinear units. A checkpoint interaction shift is an absolute difference in proportions.","",
        "| Variability cohort | Test | Assumed shift | Simulated power |","| --- | --- | ---: | ---: |"]
    for v in tabledata:
        lines.append(f"| Phase {v['cohort']} | {v['hypothesis'].replace('_',' ')} | {v['shift']:.5f} | {v['power']:.3f} |")
    lines+=["","## Measured pilot and matching performance","",f"The disjoint pilots predict {pred_hours:.2f} GPU hours for principal measurement. This extrapolation uses actual family durations for 32- and 64-word panels. It excludes supplemental lanes, model reloads and analyses.","",
        "| Checkpoint | Pilot 32-word seconds | Pilot 64-word seconds | Graph cosine discrepancy | Sensitivity tolerance |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for m in MODELS:lines.append(f"| {m.title()} | {times[m]['False']:.1f} | {times[m]['True']:.1f} | {repeat[m]['graph_cosine_error']:.6g} | {repeat[m]['secondary_tolerance']:.6g} |")
    lines+=["","The original Phase 8 source-substitution dead zone remains 1e-9 in the confirmatory test. The bootstrap and conditioning assumptions appear in the main protocol.","",
        "Across matched quartets, median ranges in topical native token count were "+", ".join(f"{v:.1f}" for v in vals["median_quartet_token_ranges"])+" tokens in wording-1 Qwen/Phi and wording-2 Qwen/Phi order. The remaining within-quartet variation is recorded for every group.",
        "",f"The mean chosen matching cost was {vals['average_matched_cost']:.4f}, compared with {vals['average_random_partition_cost']:.4f} across all proposed partitions. Families were assigned using only metadata and generated text.",""]
    (ROOT/"plan/Phase_9_Protocol_Addendum.md").write_text("\n".join(lines))
