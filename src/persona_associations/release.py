"""Host-only protocol lock, rendered report and checksummed release."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from .io import ROOT,atomic_json,digest,file_hash,read_rows,settings,write_rows

PROJECT=ROOT/"src/persona_associations"


def host_measurement_digest():
    # Hash the same input set used in each worker, without importing PyTorch on the host.
    scientific_files=[ROOT/"configs/study.json",*(ROOT/"data/stimuli").glob("*.json"),ROOT/"data/stimuli/topics.txt",
        *(PROJECT/k for k in ("io.py","stimuli.py","model.py","experiment.py","graphs.py","device.py","controls.py"))]
    return digest({p.name:file_hash(p) for p in scientific_files})


def freeze(out):
    cfg=settings()
    if (out/"protocol.json").exists():
        prior=json.loads((out/"protocol.json").read_text());d=prior.pop("digest")
        if digest(prior)!=d:raise RuntimeError("Corrupt protocol lock")
        print("Existing lock",d);return
    cal=json.loads((out/"calibration_words.json").read_text())
    selection=json.loads((out/"selection.json").read_text())
    mats=json.loads((out/"screened_materials.json").read_text())
    reviews=read_rows(out/"review_decisions.csv")
    from .stimuli import BANK
    items={sp:[i for i,row in enumerate(ls) if any(r["key"]==f"item/{sp}/{row[0]}" and r["yes"]=="1" for r in reviews)] for sp,ls in BANK["choices"].items()}
    quartets={name:[i for i in range(8) if any(r["key"]==f"quartet/{name}/{i}" and r["yes"]=="1" for r in reviews)] for name in BANK["panels"]}
    code=host_measurement_digest()
    calibration=cal["7B"]
    eligible_gates=dict(anchor=calibration["pilot_natural"]/calibration["pilot_attempts"]>=cfg["anchor_gate"],
        choice=calibration["choice_valid"]>=cfg["choice_gate"],proximal=calibration["near_logodds"]>0,
        reviewer_sanity=all(json.loads((out/"review_verbal_receipt.json").read_text())["sanity"]),
        alignment=all(json.loads((out/f"validation_{s}.json").read_text())["reset_max"]==0 for s in cfg["models"]))
    if not items["evaluate"] or not quartets["primary"]:raise ValueError("No reviewed instrument")
    from statistics import mean
    receipt=json.loads((out/"word_receipt_7B.json").read_text())
    seconds=sum(x["measured_seconds"] for x in receipt["sessions"])/max(1,sum(x["units"] for x in receipt["sessions"]))
    obj=dict(study=cfg["study"],status="prospective automated review",measurement_digest=code,
       code_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),config=cfg,
       files={p.name:file_hash(p) for p in [out/"review_decisions.csv",out/"candidate_decisions.csv",out/"screened_materials.json",out/"calibration_words.json",
               out/"topic_subjects.csv",ROOT/"configs/causal.json",ROOT/"requirements.lock",ROOT/"requirements.txt",*(PROJECT/n for n in ("wordnet.py","summaries.py","prediction.py","analysis.py","dynamics.py","populations.py","material_review.py","review.py","robustness.py","domains.py"))]},
       dynamics_source=file_hash(PROJECT/"dynamics.py"),items=items,quartets=quartets,primary_eligible=eligible_gates,
       target_and_supply=selection,attempted_pairs=len(mats),anchors_per_pair=2,prefixes=8*len(mats),
       primary_measure="Complete-word probability summed over initial capitalization and spacing, with immediate assistant turn termination. Off-diagonal additive residual.",
       sequence=["H1","H2","H1g"],formal_rules="Complete natural pairs; two-sided 95% pair bootstrap lower bound above zero, gate order, positive controls. H2 also beats zero. H1g also exceeds frequency-stratified joint-label null.",
       practical_margins={"H1":.0025,"H2_relative":.05},anchor_JS_subset=cal["development"]["anchor_JS_cut"],
       primary_layer=21,small_model="Identical locked pairs; small-model calibration failures reported; compare common complete subset.",
       phase_workload={"primary_blocks":2*len(mats),"primary_forks":8*len(mats)*88,"gold_seconds_per_development_block":seconds,
          "primary_word_gpu_hours_estimate":2*len(mats)*seconds/3600,"secondary_panel_pairs":min(8,len(mats)),"controlled_scenarios":12},
       anchors="Permit a literal final period on Yes, No, and North. Numeric-only questions require the registered digit. All four exact tokens and termination must agree.",
       figure_order=[m["pair"] for m in mats[:4]],H3="Four development and twelve evaluation families; fixed schedules, open-loop and prospective one-step MSE. An input-driven two-state competitor has the same conditional mean as gradual decay.",
       H4="Requires lower 95% limit above zero for the controlled natural Q and Y contrasts and both advantages over order-only, on independent evaluation scenarios. If eligible, validate intervention readouts on discovery-only material.",
       robustness="First eight locked pairs at anchor zero: alternative association prompt and carrier, a shared post-cue token, and singleton versus batched complete choices.",
       dependence="Leave out all pairs containing each of eight coarse automated library subjects, assigned before seeing outcomes.",
       seed=cfg["seed"],draws=cfg["draws"],engineering="Full prefix replay for primary branches, verified cache used for literal spelling likelihood. Default microbatch 16.")
    workload=[]
    for stage,model,units in [("evaluate","7B",2*len(mats)),("replicate","1.5B",2*len(mats)),
                              ("second","7B",2*min(8,len(mats))+1),("controls","7B",50)]:
        profile=next(r for r in cal["workload"] if r["size"]==model and r["stage"]=="develop")
        timer=json.loads((out/f"word_receipt_{model}.json").read_text())["sessions"]
        avg=sum(r["measured_seconds"] for r in timer)/sum(r["units"] for r in timer)
        workload.append(dict(stage=stage,model=model,blocks=units,base_p50_s=profile["p50"],base_p90_s=profile["p90"],
            word_mean_s=avg,estimated_hours=units*(profile["p50"]+avg)/3600,
            projected_base_mib=units*profile["mean_bytes"]/2**20,calibration="Development ordinary base blocks and pilot/development word runs. Extra literal suffix measurements and trajectory forks excluded."))
    obj["workload"]=workload
    obj["instrument_checks"]={"word_max_log_replay_error":1.0,"literal_termination":True,"unaligned_blocks":"supplied sensitivity only"}
    obj["digest"]=digest(obj);atomic_json(out/"protocol.json",obj)
    print("Frozen",obj["digest"],"pairs",len(mats),eligible_gates,flush=True)


def gate(out):
    rows=read_rows(out/"controlled_contrasts.csv")
    checks=[r for r in rows if r["population"]=="natural"]
    eligible=len(checks)==4 and all(r["low"] and float(r["low"])>0 for r in checks)
    result=dict(eligible=bool(eligible),stage=("eligible" if eligible else "skipped"),checks=checks,
            reason="All four prespecified lower bounds must be positive before intervening on answer tokens.")
    atomic_json(out/"intervention_gate.json",result)
    print(result["stage"],flush=True)
    return eligible


def build(out):
    from .render import tex_tables
    tex_tables(out)
    env=dict(os.environ,SOURCE_DATE_EPOCH="1797163200",FORCE_SOURCE_DATE="1",TZ="UTC")
    b=ROOT/"report/build";b.mkdir(parents=True,exist_ok=True)
    log=b/"compile.txt"
    with log.open("w") as f:
        proc=subprocess.run(["latexmk","-pdf","-interaction=nonstopmode","-halt-on-error","-file-line-error","-outdir=build","main.tex"],
                          cwd=ROOT/"report",stdout=f,stderr=subprocess.STDOUT,env=env)
    if proc.returncode:raise RuntimeError(log.read_text()[-3000:])
    s=(b/"main.log").read_text(errors="replace")
    issues=[line for line in s.splitlines() if "Overfull " in line or "undefined references" in line or "Citation" in line and "undefined" in line]
    if issues:raise RuntimeError("Layout or reference diagnostics: "+" | ".join(issues))
    shutil.copyfile(b/"main.pdf",ROOT/"report/Persona_Associations_Experimental_Report.pdf")


def release_checks(out,seal=False):
    if seal:
        from .registry import release_manifest
        release_manifest(out)
    allfiles=[*sorted((ROOT/"figures").glob("*.pdf")),ROOT/"report/Persona_Associations_Experimental_Report.pdf",
              *sorted((ROOT/"report").glob("*.tex")),ROOT/"report/references.bib",*sorted((ROOT/"report/generated").glob("*.tex"))]
    allfiles.extend([ROOT/"results/DATA_DICTIONARY.md",ROOT/"requirements.lock",*(sorted((ROOT/"plan").glob("*.pdf")))])
    allfiles.extend(p for p in sorted(out.glob("*")) if p.is_file() and p.name!="checksums.sha256")
    for path in allfiles:
        if not path.is_file() or path.stat().st_size==0:raise ValueError(f"Missing release artifact: {path}")
    registry=out/"checksums.sha256"
    actual={str(p.relative_to(ROOT)):file_hash(p) for p in allfiles}
    if seal:
        registry.write_text("".join(f"{checksum}  {name}\n" for name,checksum in sorted(actual.items())))
    expected={name:checksum for checksum,name in (line.split("  ",1) for line in registry.read_text().splitlines())}
    if expected!=actual:
        changed=[k for k in sorted(expected.keys()|actual.keys()) if expected.get(k)!=actual.get(k)]
        raise ValueError("Release checksum mismatch: "+", ".join(changed))
    print(f"Verified {len(actual)} result and report files.",flush=True)


def host_stage(stage,out):
    if stage=="freeze":freeze(out)
    elif stage=="plot":
        from .render import plot
        plot(out)
    elif stage=="report":build(out)
    elif stage in ("seal","verify-release"):release_checks(out,stage=="seal")
