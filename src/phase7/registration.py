"""Immutable pre-observation operands and local/remote opening boundary."""
from datetime import datetime,timezone
import subprocess
from .common import *


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()


def paths():
    selected=["configs/phase7.json","configs/phase4.json","scripts/phase7.py","scripts/phase7_lanes.py",
              "plan/Phase_7_Protocol.md","plan/Phase_7_Network_Theory.md"]
    for m in ("common","material","quality","populations","observer","acquire","statistics","inference","independent","registration","pilot","compression","transfer","vocabulary"):
        selected.append("src/phase7/"+m+".py")
    for pat in ("src/phase[23456]/*.py","src/persona_associations/*.py","data/phase7/*",
                "configs/phase6.json","data/phase6/families.json","results/ada_associations_v6/calibration/*","results/ada_associations_v6/instrument.json",
                "results/ada_associations_v6/core/*/*.npz","results/ada_associations_v6/core/*/*.json","results/ada_associations_v6/precision/*/N000.*",
                "results/ada_associations_v6/pilots/*/n*.npz","results/ada_associations_v6/pilots/*/n*.json",
                "results/ada_associations_v[1-6]/checksums.sha256","results/ada_associations_v7/observers/*.npz",
                "results/ada_associations_v7/population/*.npz","results/ada_associations_v7/quality/*.json",
                "results/ada_associations_v7/precision/*/U000.*","results/ada_associations_v7/core/*/U00[0-3].*"):
        selected+= [p.relative_to(ROOT).as_posix() for p in ROOT.glob(pat) if p.is_file()]
    selected+=["results/ada_associations_v7/"+f+".json" for f in ("population","observers","design","provenance","instrument","pilot_checks")]
    return sorted(set(selected))


def closed():
    assert not (OUT/"opening.json").exists()
    for m in MODELS:
        assert {p.stem for p in (OUT/"core"/m).glob("*.json")}=={f"U{j:03}" for j in range(4)}
        assert {p.stem for p in (OUT/"core"/m).glob("*.npz")}=={f"U{j:03}" for j in range(4)}
    assert not (OUT/"within").exists() and not (OUT/"extension").exists()


def check():
    freeze=read(OUT/"freeze.json");receipt=read(OUT/"opening.json")
    assert receipt["observations"]==0 and receipt["local"]==receipt["remote"]
    assert file_hash(OUT/"freeze.json")==receipt["freeze_sha256"]
    subprocess.run(["git","merge-base","--is-ancestor",receipt["local"],"HEAD"],cwd=ROOT,check=True)
    for p,h in freeze["operands"].items():assert file_hash(ROOT/p)==h,p


def run(args,device):
    assert git("branch","--show-current")=="main"
    if args==["freeze"]:
        closed();assert not (OUT/"freeze.json").exists()
        for m in MODELS:assert (OUT/"quality"/(m+".json")).is_file()
        put(OUT/"freeze.json",dict(utc=datetime.now(timezone.utc).isoformat(),base=read(ROOT/"configs/phase7.json")["base"],
            n=read(OUT/"design.json")["n"],operands={p:file_hash(ROOT/p) for p in paths()}))
    elif args==["open"]:
        closed()
        assert not git("status","--porcelain"),"Commit the entire current registration before opening"
        local=git("rev-parse","HEAD");remote=git("ls-remote","origin","refs/heads/main").split()[0]
        assert local==remote==git("rev-parse","origin/main")
        for p,h in read(OUT/"freeze.json")["operands"].items():
            assert file_hash(ROOT/p)==h,p
            assert git("ls-files","--error-unmatch",p)==p
        put(OUT/"opening.json",dict(utc=datetime.now(timezone.utc).isoformat(),local=local,remote=remote,
            observations=0,freeze_sha256=file_hash(OUT/"freeze.json")))
    else:check()
