"""Sequentially run both primary checkpoint lanes, never starting a fresh evaluation before registration."""
from pathlib import Path
import subprocess
import sys
import json
root=Path(__file__).resolve().parents[1]
mode,=sys.argv[1:]
assert mode in ("pilot","evaluation")
for model in ("qwen","phi"):
    if mode=="evaluation":
        n=json.loads((root/"results/ada_associations_v7/design.json").read_text())["n"]
        schedule=[["core",str(j),str(min(j+32,n))] for j in range(0,n,32)]+[["supplement"]]
    else:schedule=[[]]
    for options in schedule:
        subprocess.run([root/".venv/bin/python","scripts/phase7.py","acquire",mode,model,*options],cwd=root,check=True)
