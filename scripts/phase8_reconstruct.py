"""Clean, offline reconstruction from the eight releases' retained probabilities and stimulus/judge records."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

root=Path(__file__).resolve().parents[1];release="results/ada_associations_v8"
def git(*a):return subprocess.check_output(["git",*a],cwd=root,text=True).strip()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(cmd,cwd,env):subprocess.run(list(map(str,cmd)),cwd=cwd,env=env,check=True)
assert git("branch","--show-current")=="main"
commit=git("rev-parse","HEAD")
base=root/".local/phase8/rebuilds";base.mkdir(parents=True,exist_ok=True)
work=Path(tempfile.mkdtemp(prefix=commit[:9]+"-",dir=base))
with subprocess.Popen(["git","archive",commit],cwd=root,stdout=subprocess.PIPE) as source:
    subprocess.run(["tar","-x","-C",work],stdin=source.stdout,check=True)
    assert source.wait()==0
out=work/release;initial=root/release
opening=json.loads((out/"opening.json").read_text());freeze=json.loads((out/"freeze.json").read_text())
assert opening["local"]==opening["remote"] and opening["acquired_evaluation_families"]==0
assert opening["freeze_sha256"]==sha(out/"freeze.json")
subprocess.run(["git","merge-base","--is-ancestor",opening["local"],commit],cwd=root,check=True)
for p,h in freeze["operands"].items():assert sha(work/p)==h,p
local=work/".local";local.mkdir();(local/"ada.lock").symlink_to(root/".local/ada.lock")
(local/"python").symlink_to(root/".local/python",target_is_directory=True)
env={**os.environ,"GEPHI_TOOLKIT_JAR":os.environ.get("GEPHI_TOOLKIT_JAR",str(root/".local/phase2/gephi-toolkit-0.10.1-all.jar")),"SOURCE_DATE_EPOCH":"1797292800","PYTHONDONTWRITEBYTECODE":"1","HF_HUB_OFFLINE":"1"}
run(["python3","scripts/phase7_seal.py","verify"],work,env)
# Inputs include original packed measurements, pilot precision repeats and all unrestricted response samples.
keep_dirs={"core","within","different","precision","generated"}
keep_files={"freeze.json","opening.json","DICTIONARY.md","REPRODUCE.md","provenance.json","checksums.sha256","reconstruction.json","pdf_verification.json","visual_review.json"}
folders=(out,work/"figures/phase8",work/"report/phase8")
original={p.relative_to(work):sha(p) for folder in folders for p in folder.rglob("*") if p.is_file()}
expected=[]
for p in sorted(out.rglob("*")):
    if not p.is_file():continue
    rel=p.relative_to(out)
    if rel.parts[0] in keep_dirs or str(rel) in keep_files or (rel.parts[0]=="tables" and rel.name.startswith("review_")):continue
    expected.append(p.relative_to(work));p.unlink()
for folder in (work/"figures/phase8",work/"report/phase8"):
    for p in folder.rglob("*"):
        if p.is_file() and p.name not in {"style.tex", "theory.tex"}:
            expected.append(p.relative_to(work));p.unlink()
# Put the clean runner on the immutable compact family and author records only.
invoke=lambda module,*args:run([root/".venv/bin/python","scripts/phase8.py",module,*args],work,env)
invoke("material","assemble");invoke("material","audit");invoke("quality","rebuild")
for mod in ("replay","development","coupling","aggregate","representations","inventory","calibration"):invoke(mod)
for phase in ("historical","fresh"):
    if phase=="fresh":
        invoke("pilot_score");invoke("statistics");invoke("inference");invoke("independent")
    for mod in ("geometry","alignment","secondary","comparators","networks","evidence","diagnostics","gallery","panel_details","template_generalization","conditions","support_cost","alignment_control"):invoke(mod,phase)
for m in ("qwen","phi"):invoke("generated","analyze",m)
invoke("sampled_forecast")
invoke("synthesis")
run(["python3","scripts/phase8_gephi.py"],work,env)
for phase in ("historical","fresh"):run([root/".venv/bin/python","scripts/phase8_figures.py",phase],work,env)
run([root/".venv/bin/python","scripts/phase8_reports.py"],work,env)
# Compare against the archive itself, including raw inputs, and detect missing or extra artifacts.
rebuilt={p.relative_to(work):sha(p) for folder in folders for p in folder.rglob("*") if p.is_file()}
diff=sorted(str(rel) for rel in original.keys() | rebuilt.keys() if original.get(rel)!=rebuilt.get(rel))
assert not diff,{"mismatches":diff,"work":str(work)}
assert sha(work/"data/phase8/families.json")==freeze["operands"]["data/phase8/families.json"]
for p,h in freeze["operands"].items():assert sha(work/p)==h,p
run([root/".venv/bin/python","-B","-m","unittest","discover","-s","tests","-p","test_phase8_release.py"],work,env)
receipt=dict(rebuilt_commit=commit,prior_verified=7,protected_operands=len(freeze["operands"]),derived_files=len(set(expected)),
             byte_identical=True,reconstructed_stimuli=True,archived_artifacts_checked=len(original),registration=opening["local"],
             method="A new git archive with generated outputs removed ran the GPU numerical pipeline, native Gephi imports, vector plotting and LaTeX builds in order. Verified the prior manifests, input registration and file hashes.")
if (out/"checksums.sha256").is_file():
    # Re-verifying a sealed release preserves its original build receipt.
    run(["python3","scripts/phase8_seal.py","verify"],work,env)
    (local/"phase8/reconstruction.json").write_text(json.dumps(receipt,indent=2)+"\n")
else:
    (initial/"reconstruction.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(receipt,flush=True)
