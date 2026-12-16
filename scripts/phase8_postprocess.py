"""Finish scoring a completely acquired Phase 8 cohort and build the two internal documents."""
import json
import subprocess
import sys
from pathlib import Path

root=Path(__file__).resolve().parents[1]
out=root/"results/ada_associations_v8"
design=json.loads((out/"design.json").read_text())
for lane in ("core","within","different"):
    ids=design["assigned" if lane=="core" else lane]
    for m in ("qwen","phi"):
        for i in ids:
            for ext in (".npz",".json"):
                if not (out/lane/m/(i+ext)).is_file():raise SystemExit(f"Missing {lane}/{m}/{i}{ext}")
python=root/".venv/bin/python"
def run(*args):
    print(*args,flush=True)
    subprocess.run(list(map(str,args)),cwd=root,check=True)
def study(*args):run(python,"scripts/phase8.py",*args)
if sys.argv[1:]==["primary"]:
    study("registration","check")
    study("inference")
    study("independent")
elif sys.argv[1:]==["secondary"]:
    for m in ("qwen","phi"):study("generated","collect",m)
    for m in ("geometry","alignment","secondary","comparators","networks","evidence","diagnostics","gallery","panel_details","template_generalization","conditions","support_cost","alignment_control"):study(m,"fresh")
    study("sampled_forecast")
    study("synthesis")
    run("python3","scripts/phase8_gephi.py")
    for phase in ("historical","fresh"):run(python,"scripts/phase8_figures.py",phase)
    run(python,"scripts/phase8_reports.py")
else:raise SystemExit("Choose primary or secondary")
