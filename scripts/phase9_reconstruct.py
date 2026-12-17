"""Clean, hardware-locked rebuild from retained native assay records in an isolated Git archive."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys

root=Path(__file__).resolve().parents[1];target=Path("results/ada_associations_v9")
def git(*args):return subprocess.check_output(["git",*args],cwd=root,text=True).strip()
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def js(p):return json.loads(p.read_text())
assert git("branch","--show-current")=="main"
registration_only=sys.argv[1:]==["--registration-only"]
assert registration_only or not sys.argv[1:],"Choose the full reconstruction or --registration-only"
commit=(git("log","-1","--diff-filter=A","--format=%H","--",str(target/"opening.json")) if registration_only else git("rev-parse","HEAD"))
folder=root/".local/phase9/rebuilds";folder.mkdir(parents=True,exist_ok=True)
work=Path(tempfile.mkdtemp(prefix=commit[:9]+"-",dir=folder))
with subprocess.Popen(["git","archive",commit],cwd=root,stdout=subprocess.PIPE) as arc:
    subprocess.run(["tar","-x","-C",work],stdin=arc.stdout,check=True)
    assert arc.wait()==0
out=work/target;initial=root/target
o=js(out/"opening.json");f=js(out/"freeze.json")
assert o["local"]==o["remote"] and o["fresh_observations"]==0 and o["freeze_sha256"]==sha(out/"freeze.json")
subprocess.run(["git","merge-base","--is-ancestor",o["local"],commit],cwd=root,check=True)
for name,h in f["operands"].items():assert sha(work/name)==h,name
local=work/".local";local.mkdir();(local/"ada.lock").symlink_to(root/".local/ada.lock")
for name in ("models","python","phase2","phase5"):(local/name).symlink_to(root/".local"/name,target_is_directory=True)
cache=local/"phase9";cache.mkdir()
env={**os.environ,"SOURCE_DATE_EPOCH":"1797379200","PYTHONDONTWRITEBYTECODE":"1","HF_HUB_OFFLINE":"1","TZ":"UTC"}
def run(*cmd):subprocess.run(list(map(str,cmd)),cwd=work,env=env,check=True)
def invoke(mod,*args):run(root/".venv/bin/python","scripts/phase9.py",mod,*args)
run("python3","scripts/phase8_seal.py","verify")
directories=[out,work/"figures/phase9",work/"report/phase9",work/"data/phase9"]
original={p.relative_to(work):sha(p) for d in directories for p in d.rglob("*") if p.is_file()}
raw={"core","alternate","originalends","lag0","lag4","base8","lag16","repeat0","repeat8","short8","quality","precision"}
keep={"freeze.json","opening.json","DICTIONARY.md","REPRODUCE.md","checksums.sha256","visual_review.json","reconstruction.json","registration_reconstruction.json"}
fit=cache/"frozen";fit.mkdir()
fitpaths=[p for pat in ("modes/*.npz","observers/*.npz","semantic.npz","semantic.json","mode_training.json","observer_fit.json") for p in out.glob(pat)]
for p in fitpaths:
    dest=fit/p.relative_to(out);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
derived=[]
for p in list(out.rglob("*")):
    if not p.is_file():continue
    rel=p.relative_to(out)
    if rel.parts[0] in raw or str(rel) in keep or (rel.parts[0]=="tables" and p.name.startswith("review_")):continue
    derived.append(p.relative_to(work));p.unlink()
for d in (work/"figures/phase9",work/"report/phase9"):
    for p in list(d.rglob("*")):
        if p.is_file():derived.append(p.relative_to(work));p.unlink()
for n in ("roster.json","families.json","matched.json","roster_replacements.json","scope_audit.json"):
    p=work/"data/phase9"/n;derived.append(p.relative_to(work));p.unlink()
invoke("planning");invoke("material","roster");invoke("material","assemble");invoke("scope","verify");invoke("matching","match")
invoke("semantic");invoke("predictors");invoke("modes","fit");invoke("fixtures");invoke("refit_check",fit)
refit=js(cache/"refit_comparison.json")
for p in fitpaths:shutil.copyfile(fit/p.relative_to(out),p)
for phase in ("7","8"):
    for mod in ("observation","templates","audit","modes","controls","identification","networks","interpret"):invoke(mod,phase)
invoke("panel_check");invoke("power");invoke("preflight")
for name,h in f["operands"].items():assert sha(work/name)==h,name
if registration_only:
    run(root/".venv/bin/python","scripts/phase9_figures.py","signed_loadings")
else:
    run("python3","scripts/phase9_checkpoint_identity.py")
    run(root/".venv/bin/python","scripts/phase9_postprocess.py","--compute","--rescore","--render")
    review=js(out/"visual_review.json")
    sheet_folder=cache/"page_review"
    reviewed={row["contact_sheet"]:row["sha256"] for row in review["sheets"]}
    rendered={p.name:sha(p) for p in sheet_folder.glob("*.jpg")}
    assert rendered==reviewed,"Clean contact sheets differ from the visually reviewed renders"
    for name,expected in review["documents"].items():
        assert sha(work/"report/phase9"/name)==expected,name
run(root/".venv/bin/python","-m","unittest","discover","-s","tests","-p","test_phase9_release.py","-v")
rebuilt={p.relative_to(work):sha(p) for d in directories for p in d.rglob("*") if p.is_file()}
diff=[str(n) for n in sorted(set(original)|set(rebuilt)) if original.get(n)!=rebuilt.get(n)]
(cache/"differences.json").write_text(json.dumps(diff,indent=2)+"\n")
assert not diff,("Reconstruction differences",work,diff[:25])
rc=dict(commit=commit,registration=o["local"],freeze_operands=len(f["operands"]),archived_artifacts_checked=len(original),
    derived_files=len(derived),historical_refit=refit,all_downstream_byte_identical=True,
    scope="Clean Git archive, repeated stimulus matching, independent GPU refits, all three cohort analyses, native Gephi verification, every PDF and SVG, and complete rendered-page QA. Primary scoring uses the originally frozen coefficients.")
if registration_only:
    rc["scope"]="Exact opening archive with zero candidate observations. Rebuilt the roster, match, calibration, historical refits, both development-cohort analyses, historical illustrations, power and fixtures."
    path=(cache if (initial/"checksums.sha256").exists() else initial)/"registration_reconstruction.json"
else:
    rc["visually_reviewed_contact_sheets_reproduced"]=len(rendered)
    path=(cache if (out/"checksums.sha256").exists() else initial)/"reconstruction.json"
path.write_text(json.dumps(rc,indent=2)+"\n")
if not registration_only and (out/"checksums.sha256").exists():run("python3","scripts/phase9_seal.py","verify")
print("Rebuilt",len(derived),"derived products from",commit,"archive",work,flush=True)
