"""Freeze operative inputs and verify a direct readback of the prospective remote commit."""

import subprocess
from datetime import datetime, timezone
from .common import *


def git(*cmd):
    return subprocess.check_output(["git", *cmd], cwd=ROOT, text=True).strip()


def operands():
    paths = set()
    for pat in (
        "plan/Phase_5*.md",
        "configs/phase5.json",
        "src/phase5/*.py",
        "scripts/phase5.py",
        "data/phase5/*",
        "tests/test_phase5*.py",
        "results/ada_associations_v5/battery/*.json",
        "results/ada_associations_v5/calibration/*",
        "results/ada_associations_v5/text/*",
        "results/ada_associations_v5/theory.json",
        "results/ada_associations_v5/precision/*",
        "results/ada_associations_v4/panel.json",
        "results/ada_associations_v3/vocabulary.json",
        "configs/phase4.json",
        "configs/reviewer_files.json",
        "src/phase4/*.py",
        "src/phase3/*.py",
        "src/persona_associations/*.py",
        "results/ada_associations_v[1-4]/checksums.sha256",
    ):
        paths.update(ROOT.glob(pat))
    for lane in ("core", "pool", "access", "dense"):
        for cohort in ("P00[0-9]", "P01[0-5]"):
            paths.update((OUT / lane).glob(f"*/{cohort}.*"))
    paths.update((OUT / "discovery").glob("*"))
    presentation = {
        "figures.py",
        "plates.py",
        "networks.py",
        "reporting.py",
        "atlas_text.py",
    }
    return {
        p.relative_to(ROOT).as_posix(): file_hash(p)
        for p in sorted(paths)
        if p.is_file()
        and not (p.parent == ROOT / "src/phase5" and p.name in presentation)
    }


def clean():
    assert not (OUT / "primary.json").exists()
    for lane in ("core", "pool", "dense", "access"):
        for p in (OUT / lane).glob("*/*.json"):
            assert read(p).get("split") != "evaluation"


def check():
    a = read(OUT / "heldout_open.json")
    f = read(OUT / "freeze.json")
    assert (
        a["local_main"] == a["remote_main"]
        and a["prior_evaluation_observations"] == 0
        and file_hash(OUT / "freeze.json") == a["freeze_sha256"]
    )
    assert all(file_hash(ROOT / p) == h for p, h in f["operands"].items())
    assert git("branch", "--show-current") == "main"
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", a["local_main"], "HEAD"],
        cwd=ROOT,
        check=True,
    )


def run(args, device):
    assert git("branch", "--show-current") == "main"
    if args == ["freeze"]:
        clean()
        for required in (
            "calibration/preflight.json",
            "calibration/fit.json",
            "calibration/streamed_pilot.json",
            "battery/properties.json",
            "pool/qwen/P009.json",
            "pool/phi/P009.json",
            "precision/nemo_P000.json",
            "dense/qwen/P008.json",
            "access/qwen/P000.json",
            "access/phi/P000.json",
        ):
            assert (OUT / required).is_file(), required
        assert (DATA / "review_adjudicate.csv").is_file()
        put(
            OUT / "freeze.json",
            dict(
                utc=datetime.now(timezone.utc).isoformat(),
                phase4_reference=BASE,
                previous_main=git("rev-parse", "HEAD"),
                heldout_observations=0,
                allocation=[8, 8, 160],
                models=ORIGINAL["models"],
                seed=SEED,
                operands=operands(),
                device=device,
            ),
        )
    elif args == ["open"]:
        if (OUT / "heldout_open.json").exists():
            check()
            return
        clean()
        f = read(OUT / "freeze.json")
        assert f["operands"] == operands()
        local = git("rev-parse", "HEAD")
        remote = git("ls-remote", "origin", "refs/heads/main").split()[0]
        assert (
            local == remote
            and git("show", local + ":results/ada_associations_v5/freeze.json")
            == (OUT / "freeze.json").read_text().strip()
        )
        assert set(f["operands"]) <= set(
            git("ls-tree", "-r", "--name-only", local).splitlines()
        )
        assert not git("diff", local, "--", *f["operands"])
        put(
            OUT / "heldout_open.json",
            dict(
                utc=datetime.now(timezone.utc).isoformat(),
                local_main=local,
                remote_main=remote,
                prior_evaluation_observations=0,
                freeze_sha256=file_hash(OUT / "freeze.json"),
            ),
        )
        check()
    else:
        raise ValueError(args)
