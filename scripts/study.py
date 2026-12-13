"""Single entry point. CPU-only rendering never imports the model or torch."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/".local/python"))
sys.path.insert(0,str(ROOT/"src"))
from persona_associations.io import atomic_json,settings

STAGES={"trajectory-diagnostics":"Audit matched endings and equal-information one-step forecasts","source-sensitivity":"Compare material origins and states before and after the answer","seal":"Write checksums for completed result tables and graphics","domains":"Classify topic titles blind to both pairing and outcomes","robustness":"Repeat with independent prompts, token positions and decode batch sizes","words":"Score complete words and end of turn", "calibrate-words":"Calibrate the complete-word instrument","reconcile":"Adjudicate blind disagreements with explicit generated verbal judgments","material":"Write, screen and reconcile fresh candidate topics", "assemble":"Register screened and position-matched topics","audit-choices":"Blind local agent audit of complete generated choices","alternates":"Replay genuinely identical registered alternate natural suffixes","review":"Run a blinded local reviewer or the dispute adjudicator", "calibrate":"Evaluate development gates and design precision","preflight":"Verify UUID masking and a known CUDA result","validate-inputs":"Check split and token integrity",
        "test":"Validate hooks, replay, greedy generation and restart integrity","theory":"Evaluate constructed numerical checks",
        "pilot":"Run pilot and controls","develop":"Measure development topics and scenarios","freeze":"Lock exploratory protocol",
        "evaluate":"Run untouched automated evaluation topics","confirm":"Inspect formal confirmation eligibility",
        "replicate":"Run the smaller model on the same evaluation topics","second":"Repeat on the second node bank",
        "controls":"Run ordinary-history ablations and controlled relations","dynamics":"Follow unprobed schedules",
        "intervene":"Assess eligibility for answer-site intervention","analyze":"Analyze all registered populations",
        "plot":"Rebuild vector figures from released numeric tables","report":"Compile the internal report",
        "verify-release":"Verify the published tables and report materials"}


def main():
    parser=argparse.ArgumentParser(description="Matched-answer research. "+ " | ".join(f"{k}: {v}" for k,v in STAGES.items()))
    parser.add_argument("stage",choices=STAGES)
    parser.add_argument("--model",choices=["1.5B","7B"],default="7B")
    parser.add_argument("--out",type=Path,default=ROOT/"results"/settings()["study"])
    parser.add_argument("--training-only",action="store_true",help="Replay only pilot and development indices in the words and alternates stages.")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--limit",type=int,help="Run a prefix of the unit manifest for instrumentation.")
    parser.add_argument("--role",choices=["qwen","phi","adjudicate"],default="qwen")
    parser.add_argument("--action",choices=["write-qwen","write-phi","screen-qwen","screen-phi","resolve"])
    args=parser.parse_args()
    stage=args.stage
    os.chdir(ROOT)
    if args.dry_run:
        print(STAGES[stage],args.model,args.out)
        if stage in ("pilot","develop","evaluate","replicate","second","controls"):
            from persona_associations.experiment import units
            from transformers import AutoTokenizer
            t=AutoTokenizer.from_pretrained(ROOT/".local/models"/args.model,local_files_only=True)
            print("\n".join(u["id"] for u in units(t,stage,args.model,args.out)))
        return
    args.out.mkdir(parents=True,exist_ok=True)
    if stage=="confirm":
        print(json.loads((args.out/"protocol.json").read_text())["primary_eligible"],flush=True)
        stage="evaluate"
    if stage=="intervene":
        from persona_associations.release import gate
        if not gate(args.out):return
    if stage in ("plot","report","seal","verify-release","freeze"):
        from persona_associations.release import host_stage
        host_stage(stage,args.out)
        return
    if stage=="validate-inputs":
        from transformers import AutoTokenizer
        from persona_associations.stimuli import validate
        tok=AutoTokenizer.from_pretrained(ROOT/".local/models"/args.model,local_files_only=True)
        rows=validate(tok)
        atomic_json(args.out/"materials.json",rows)
        print(f"Validated {len(rows)} exploratory pairs.")
        return
    import fcntl
    (ROOT/".local").mkdir(exist_ok=True)
    worker_lock=(ROOT/".local/ada.lock").open("a+")
    fcntl.flock(worker_lock,fcntl.LOCK_EX)
    from persona_associations.device import isolate
    receipt=isolate()
    print(receipt,flush=True)
    import torch
    torch.manual_seed(settings()["seed"])
    with torch.inference_mode():
        if stage=="intervene":
            from persona_associations.intervention import run
            run(args.out,receipt)
        elif stage=="preflight":
            atomic_json(args.out/"device.json",receipt)
        elif stage=="alternates":
            from persona_associations.populations import ensure_alternates
            ensure_alternates(args.out,args.model,args.training_only)
        elif stage=="domains":
            from persona_associations.domains import classify
            classify(args.out)
        elif stage=="trajectory-diagnostics":
            from persona_associations.trajectory_diagnostics import run
            run(args.out)
        elif stage=="source-sensitivity":
            from persona_associations.source_sensitivity import run
            run(args.out)
        elif stage=="robustness":
            from persona_associations.robustness import run
            run(args.out)
        elif stage=="reconcile":
            from persona_associations.review import reconcile
            reconcile(args.out)
        elif stage=="material":
            from persona_associations.material_review import run_material
            run_material(args.out,args.action)
        elif stage=="assemble":
            from persona_associations.material_review import assemble
            assemble(args.out)
        elif stage=="audit-choices":
            from persona_associations.review import audit_choices
            audit_choices(args.out)
        elif stage=="review":
            from persona_associations.review import run_review
            run_review(args.out,args.role)
        elif stage=="words":
            from persona_associations.wordnet import run
            run(args.out,args.model,args.training_only)
        elif stage in ("calibrate","calibrate-words"):
            from persona_associations.analysis import calibrate
            calibrate(args.out,stage=="calibrate-words")
        elif stage=="test":
            from persona_associations.validation import check_model
            atomic_json(args.out/f"validation_{args.model}.json",check_model(args.model))
        elif stage=="theory":
            from persona_associations.graphs import theory
            atomic_json(args.out/"theory_checks.json",theory())
        elif stage=="analyze":
            from persona_associations.analysis import analyze
            analyze(args.out)
        elif stage=="dynamics":
            from persona_associations.dynamics import run
            run(args.model,args.out,receipt)
        else:
            from persona_associations.experiment import run_stage
            run_stage(stage,args.model,args.out,receipt,args.limit)


if __name__=="__main__":
    main()
