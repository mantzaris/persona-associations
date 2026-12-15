"""Pin and audit the pre-observation boundary for the Phase 8 held-out sample."""
import subprocess
from datetime import datetime,timezone
from .common import *


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()


def relative(p):return p.relative_to(ROOT).as_posix()


def operands():
    paths=[ROOT/p for p in ("plan/Phase_8_Protocol.md","plan/Phase_8_Network_Theory.md","scripts/phase8.py",
        "scripts/phase8_lanes.py","configs/phase4.json","configs/phase6.json","configs/phase7.json",
        "configs/phase8.json","results/ada_associations_v6/instrument.json","results/ada_associations_v7/observers.json",
        "results/ada_associations_v8/design.json","results/ada_associations_v8/development.json","results/ada_associations_v8/calibration.json")]
    for name in ("common","operators","development","acquire","statistics","inference","independent","material","quality","registration","generated",
                 "geometry","secondary","alignment","representations","coupling","aggregate","calibration","comparators","inventory"):
        paths.append(ROOT/("src/phase8/"+name+".py"))
    for pat in ("src/phase[234567]/*.py","src/persona_associations/*.py","data/phase8/*.json","results/ada_associations_v[1-7]/checksums.sha256",
        "results/ada_associations_v7/observers/*.npz","results/ada_associations_v6/calibration/*.npz","results/ada_associations_v8/operators/*.npz",
        "results/ada_associations_v8/historical/*.npz","results/ada_associations_v8/core/*/V00[0-7].*",
        "results/ada_associations_v8/different/*/V00[0-7].*","results/ada_associations_v8/selectors/*.npz",
        "results/ada_associations_v8/quality/*.json","results/ada_associations_v8/precision/*/*"):
        paths.extend(ROOT.glob(pat))
    return sorted({relative(p) for p in paths if p.is_file()})


def closed():
    assigned=set(read(OUT/"design.json")["assigned"])
    for kind in ("core","different","within","generated"):
        for p in (OUT/kind).glob("*/*"):
            assert p.stem not in assigned,p
    assert not (OUT/"primary.json").exists()
    for m in MODELS:
        assert {p.stem for p in (OUT/"core"/m).glob("*.npz")}=={f"V{i:03}" for i in range(8)}


def check():
    freeze=read(OUT/"freeze.json");opening=read(OUT/"opening.json")
    assert opening["local"]==opening["remote"] and opening["acquired_evaluation_families"]==0
    assert file_hash(OUT/"freeze.json")==opening["freeze_sha256"]
    assert git("branch","--show-current")=="main"
    subprocess.run(["git","merge-base","--is-ancestor",opening["local"],"HEAD"],cwd=ROOT,check=True)
    for p,h in freeze["operands"].items():assert file_hash(ROOT/p)==h,p


def run(args,device):
    assert git("branch","--show-current")=="main"
    if args==["freeze"]:
        closed();assert not (OUT/"freeze.json").exists()
        for m in MODELS:assert (OUT/"quality"/(m+".json")).is_file()
        put(OUT/"freeze.json",dict(base=BASE,utc=datetime.now(timezone.utc).isoformat(),n=read(OUT/"design.json")["n"],
            operands={p:file_hash(ROOT/p) for p in operands()}))
    elif args==["open"]:
        closed();assert not (OUT/"opening.json").exists()
        tracked=set(git("ls-files").splitlines());f=read(OUT/"freeze.json")
        for p,h in f["operands"].items():assert p in tracked and file_hash(ROOT/p)==h,p
        assert not git("status","--porcelain")
        local=git("rev-parse","HEAD");remote=git("ls-remote","origin","refs/heads/main").split()[0]
        assert local==remote==git("rev-parse","origin/main")
        put(OUT/"opening.json",dict(local=local,remote=remote,utc=datetime.now(timezone.utc).isoformat(),acquired_evaluation_families=0,
            freeze_sha256=file_hash(OUT/"freeze.json")))
    else:check()
