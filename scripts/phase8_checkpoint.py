"""Publish completed, paired measurement units on main without reading their outcome values."""
import json
from pathlib import Path
import subprocess
import sys
root=Path(__file__).resolve().parents[1]
base=Path("results/ada_associations_v8")
n=int(sys.argv[1])
d=json.loads((root/base/"design.json").read_text())
assert n in (64,192,320,d["n"]) and n<=d["n"]
assert subprocess.check_output(["git","branch","--show-current"],cwd=root,text=True).strip()=="main"
paths=[str(base/"core"/m/(i+ext)) for i in d["assigned"][:n] for m in ("qwen","phi") for ext in (".json",".npz")]
assert all((root/p).is_file() for p in paths),"Paired acquisition checkpoint incomplete"
for i in range(0,len(paths),256):subprocess.run(["git","add","--",*paths[i:i+256]],cwd=root,check=True)
if subprocess.run(["git","diff","--quiet","--cached"],cwd=root).returncode==1:
    subprocess.run(["git","commit","-m",f"Archive paired Phase 8 measurements through {n} assigned families"],cwd=root,check=True)
subprocess.run(["git","push","origin","main"],cwd=root,check=True)
