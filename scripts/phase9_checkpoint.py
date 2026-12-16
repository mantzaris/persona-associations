"""Archive complete paired measurement units without examining their outcome values."""
from pathlib import Path
import json
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
out=Path("results/ada_associations_v9")
def git(*args):return subprocess.run(["git",*args],cwd=root,check=True)
limit=int(sys.argv[1]);d=json.loads((root/out/"design.json").read_text())
assert limit in (96,288,576,864,1152) and len(d["assigned"])>=limit
assert subprocess.check_output(["git","branch","--show-current"],cwd=root,text=True).strip()=="main"
paths=[str(out/"core"/m/(key+ext)) for key in d["assigned"][:limit] for m in ("phi","qwen") for ext in (".json",".npz")]
assert all((root/p).is_file() for p in paths)
staged=set(subprocess.check_output(["git","diff","--cached","--name-only","-z"],cwd=root).decode().split(chr(0)))-{""}
assert staged.issubset(set(paths)),"Unrelated staged changes must be preserved"
for j in range(0,len(paths),256):git("add","--",*paths[j:j+256])
if subprocess.run(["git","diff","--quiet","--cached"],cwd=root).returncode:git("commit","-m",f"Preserve paired Phase 9 observations through {limit} assigned families")
git("push","origin","main")