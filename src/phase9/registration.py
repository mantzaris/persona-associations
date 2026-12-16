"""Freeze the scientific inputs and verify live main before the first confirmatory observation."""
import subprocess
from datetime import datetime,timezone
from .common import *

def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()

def paths():
    pats=("plan/Phase_9*.md","scripts/phase9.py","scripts/phase9_lanes.py","configs/phase[346789].json",
          *["src/phase9/"+name+".py" for name in ("common","registration","acquire","audit","cases","cohort","controls","extensions","fixtures","identification","matching","material","modes","networks","observation","panel_check","planning","power","preflight","predictors","scope","semantic","stats","templates","interpret")],
          "src/phase[2345678]/*.py","src/persona_associations/*.py","data/phase9/*.json","data/phase9/REVIEW.md",
          "results/ada_associations_v[1-8]/checksums.sha256","results/ada_associations_v6/instrument.json",
          "results/ada_associations_v6/calibration/*.npz","results/ada_associations_v8/operators/*.npz",
          "results/ada_associations_v8/coupling/*.npz","results/ada_associations_v8/precision/*/tolerance.json",
          "results/ada_associations_v9/design.json","results/ada_associations_v9/quality/*.json","results/ada_associations_v9/precision/*",
          "results/ada_associations_v9/materials.json","results/ada_associations_v9/planning.json","results/ada_associations_v9/secondary_power.json","results/ada_associations_v9/preflight.json",
          "results/ada_associations_v9/fixtures.json","results/ada_associations_v9/historical_panel_validation.json","results/ada_associations_v9/observer_fit.json","results/ada_associations_v9/observers/*.npz",
          "results/ada_associations_v9/modes/*.npz","results/ada_associations_v9/mode_training.json","results/ada_associations_v9/semantic.*",
          "results/ada_associations_v9/core/*/W000[0-7].*","results/ada_associations_v9/decisions_[78].json")
    return sorted({p.relative_to(ROOT).as_posix() for pat in pats for p in ROOT.glob(pat) if p.is_file()})

def closed():
    d=read(OUT/"design.json");pilots=set(d["pilot"])
    assert len(d["assigned"])==1152 and len(set(d["assigned"])&pilots)==0 and len(d["full"])==192
    for m in MODELS:
        assert {p.stem for p in (OUT/"core"/m).glob("*.npz")}==pilots
        assert {p.stem for p in (OUT/"core"/m).glob("*.json")}==pilots
        assert (OUT/"quality"/(m+".json")).exists() and (OUT/"precision"/(m+".json")).exists()
    for lane in ("alternate","originalends","base8","lag0","lag4","lag16","repeat0","repeat8","short8"):assert not list((OUT/lane).glob("*/*"))
    assert not (OUT/"decisions_9.json").exists()
    for name in ("secondary_power.json","preflight.json","fixtures.json","decisions_7.json","decisions_8.json"):assert (OUT/name).is_file()
    assert (ROOT/"plan/Phase_9_Protocol.md").is_file()

def check():
    f=read(OUT/"freeze.json");o=read(OUT/"opening.json")
    assert o["local"]==o["remote"] and o["fresh_observations"]==0
    assert file_hash(OUT/"freeze.json")==o["freeze_sha256"] and git("branch","--show-current")=="main"
    subprocess.run(["git","merge-base","--is-ancestor",o["local"],"HEAD"],cwd=ROOT,check=True)
    for p,h in f["operands"].items():assert file_hash(ROOT/p)==h,p

def run(args,device):
    assert git("branch","--show-current")=="main"
    if args==["freeze"]:
        closed();assert not (OUT/"freeze.json").exists()
        put(OUT/"freeze.json",dict(base=BASE,utc=datetime.now(timezone.utc).isoformat(),device=device,
            prior_manifests=8,fresh_observations=0,operands={p:file_hash(ROOT/p) for p in paths()}))
    elif args==["open"]:
        closed();assert not (OUT/"opening.json").exists()
        f=read(OUT/"freeze.json");tracked=set(git("ls-files").splitlines())
        assert all(p in tracked and file_hash(ROOT/p)==h for p,h in f["operands"].items())
        assert not git("status","--porcelain");local=git("rev-parse","HEAD");remote=git("ls-remote","origin","refs/heads/main").split()[0]
        assert local==remote==git("rev-parse","origin/main")
        put(OUT/"opening.json",dict(local=local,remote=remote,utc=datetime.now(timezone.utc).isoformat(),
            fresh_observations=0,freeze_sha256=file_hash(OUT/"freeze.json")))
    elif args==["check"]:check()
    else:raise ValueError(args)