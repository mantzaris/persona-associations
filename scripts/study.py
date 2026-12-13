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

STAGES={"preflight":"Verify UUID masking and a known CUDA result","validate-inputs":"Check split and token integrity",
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
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--limit",type=int,help="Run a prefix of the unit manifest for instrumentation.")
    args=parser.parse_args()
    stage=args.stage
    os.chdir(ROOT)
    if args.dry_run:
        print(STAGES[stage],args.model,args.out)
        if stage in ("pilot","develop","evaluate","replicate","second","controls"):
            from persona_associations.experiment import units
            from transformers import AutoTokenizer
            t=AutoTokenizer.from_pretrained(ROOT/".local/models"/args.model,local_files_only=True)
            print("\n".join(u["id"] for u in units(t,stage,args.model)))
        return
    args.out.mkdir(parents=True,exist_ok=True)
    if stage in ("plot","report","verify-release","freeze","confirm","intervene"):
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
    from persona_associations.device import isolate
    receipt=isolate()
    print(receipt,flush=True)
    import torch
    torch.manual_seed(settings()["seed"])
    with torch.inference_mode():
        if stage=="preflight":
            atomic_json(args.out/"device.json",receipt)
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
