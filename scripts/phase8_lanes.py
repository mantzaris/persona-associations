"""Serial, resumable assay orchestration; each stage reacquires the single physical GPU lock."""
from pathlib import Path
import subprocess
import sys
import json

root=Path(__file__).resolve().parents[1]
out=root/"results/ada_associations_v8"
def call(*args):
    subprocess.run([root/".venv/bin/python","scripts/phase8.py",*args],cwd=root,check=True)

if sys.argv[1:]==["pilot"]:
    assert (root/"data/phase8/families.json").is_file()
    for m in ("qwen","phi"):
        call("acquire","pilot",m)
    call("quality","provenance")
    for m in ("qwen","phi"):
        call("quality",m)
    call("statistics")
elif sys.argv[1:]==["evaluation"]:
    assert (out/"opening.json").is_file()
    d=json.loads((out/"design.json").read_text())
    for j in range(0,d["n"],32):
        for m in ("qwen","phi"):
            call("acquire","evaluation",m,"core",str(j),str(min(d["n"],j+32)))
    for m in ("qwen","phi"):
        for lane in ("different","within"):
            call("acquire","evaluation",m,lane,"0",str(len(d[lane])))
else:raise SystemExit("Choose pilot or evaluation")
