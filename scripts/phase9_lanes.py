"""Acquire the complete registered cohort. Each batch rechecks the pinned operands."""
import json
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
out=root/"results/ada_associations_v9"
def call(*args):
    subprocess.run([root/".venv/bin/python","scripts/phase9.py",*args],cwd=root,check=True)

if __name__=="__main__":
    assert sys.argv[1:]==["evaluation"] and (out/"opening.json").is_file()
    d=json.loads((out/"design.json").read_text())
    for start in range(0,len(d["assigned"]),48):
        stop=min(len(d["assigned"]),start+48)
        for m in ("phi","qwen"):
            call("acquire","evaluation",m,"core",str(start),str(stop))
        if stop in (96,288,576,864,1152):
            subprocess.run([sys.executable,"scripts/phase9_checkpoint.py",str(stop)],cwd=root,check=True)
    for analysis in ("observation","templates","audit"):
        call(analysis,"9")
    for lane in ("originalends","alternate","base8","lag0","lag4","lag16","repeat0","repeat8","short8"):
        ids=d[lane if lane in ("originalends","alternate") else "intervention"]
        for m in ("phi","qwen"):call("acquire","evaluation",m,lane,"0",str(len(ids)))