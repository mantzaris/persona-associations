"""Verify a prospective remote main registration before any evaluation inference."""

from datetime import datetime, timezone
import subprocess
from .common import *


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def inputs():
    patterns = [
        "plan/Phase_6*.md",
        "configs/phase6.json",
        "data/phase6/*",
        "scripts/phase6.py",
        "scripts/phase6_provenance.py",
        "tests/test_phase6_cuda.py",
        "configs/phase4.json",
        "src/phase[2345]/*.py",
        "src/persona_associations/*.py",
        "results/ada_associations_v[1-5]/checksums.sha256",
        "results/ada_associations_v6/instrument.json",
        "results/ada_associations_v6/theory.json",
        "results/ada_associations_v6/provenance.json",
        "results/ada_associations_v6/observer_fixtures.json",
        "results/ada_associations_v6/development_initial_menu.json",
    ]
    paths = {p for pat in patterns for p in ROOT.glob(pat) if p.is_file()}
    primary_modules = (
        "common",
        "assay",
        "material",
        "graph",
        "inference",
        "precision",
        "calibrate",
        "statistics",
        "theory",
        "registration",
        "text_features",
        "screen",
        "sampling_validation",
        "observer_checks",
        "audit",
        "finite",
        "robustness",
        "network_stats",
    )
    paths.update(ROOT / "src/phase6" / (name + ".py") for name in primary_modules)
    for sub in ("features", "calibration", "pilots", "reference", "precision", "sampling"):
        paths.update(p for p in (OUT / sub).rglob("*") if p.is_file())
    for m in CFG["models"]:
        for i in range(32):
            paths.update((OUT / "core" / m).glob(f"N{i:03}.*"))
    return {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(paths)}


def no_evaluation():
    assert not (OUT / "primary.json").exists()
    for lane in ("core", "within", "lags", "precision", "sampling"):
        for m in CFG["models"]:
            for p in (OUT / lane / m).glob("N*"):
                assert int(p.stem[1:]) < 32, p
    # Runtime acquisition caches are also inspected before the first evaluation call.
    for path in (CACHE / "cells").glob("*/*/N*"):
        assert int(path.name[1:]) < 32, path


def check():
    opening = read(OUT / "heldout_open.json")
    freeze = read(OUT / "freeze.json")
    assert (
        git("branch", "--show-current") == "main"
        and opening["local_main"] == opening["remote_main"]
    )
    assert (
        opening["evaluation_observations"] == 0
        and file_hash(OUT / "freeze.json") == opening["freeze_sha256"]
    )
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", opening["remote_main"], "HEAD"], cwd=ROOT, check=True
    )
    for p, h in freeze["operands"].items():
        assert file_hash(ROOT / p) == h, p


def run(args, device):
    assert git("branch", "--show-current") == "main"
    if args == ["freeze"]:
        no_evaluation()
        from .graph import GRAPH, OTHER

        assert read(OUT / "observer_fixtures.json")["operators"] == 3 * len(GRAPH) + len(OTHER)
        assert [
            f["index"] for f in read(DATA / "families.json") if f["split"] == "evaluation"
        ] == list(range(32, 192))
        initial = read(OUT / "development_initial_menu.json")["models"]
        for m in CFG["models"]:
            updated = read(OUT / "calibration" / (m + ".json"))
            assert len(updated["rows"]) == 2 * (len(OTHER) + 3 * len(GRAPH))
            unchanged = {r["key"]: r for r in updated["rows"]}
            assert all(unchanged[r["key"]] == r for r in initial[m]["rows"])
            for n in (
                "calibration/" + m + ".json",
                "calibration/" + m + ".npz",
                "precision/" + m + "/N000.json",
                "features/screen_" + m + ".json",
                "sampling/" + m + "/N016.json",
            ):
                assert (OUT / n).exists(), n
            assert len(list((OUT / "core" / m).glob("N*.json"))) == 32
        assert all(
            (OUT / name).is_file()
            for name in (
                "theory.json",
                "provenance.json",
                "observer_fixtures.json",
                "features/lexical.json",
            )
        )
        assert not (OUT / "freeze.json").exists()
        put(
            OUT / "freeze.json",
            dict(
                utc=datetime.now(timezone.utc).isoformat(),
                reference=CFG["reference"],
                evaluation=CFG["evaluation"],
                device=device["device_id"],
                operands=inputs(),
                selected={
                    m: read(OUT / "calibration" / (m + ".json"))["choices"] for m in CFG["models"]
                },
            ),
        )
    elif args == ["open"]:
        no_evaluation()
        assert not (OUT / "heldout_open.json").exists()
        f = read(OUT / "freeze.json")
        head = git("rev-parse", "HEAD")
        remote = git("ls-remote", "origin", "refs/heads/main").split()[0]
        assert (
            head == remote
            and git("show", head + ":results/ada_associations_v6/freeze.json")
            == (OUT / "freeze.json").read_text().strip()
        )
        assert set(f["operands"]) <= set(git("ls-tree", "-r", "--name-only", head).splitlines())
        for path, h in f["operands"].items():
            assert file_hash(ROOT / path) == h, path
        assert not git("diff", head, "--", *f["operands"])
        put(
            OUT / "heldout_open.json",
            dict(
                utc=datetime.now(timezone.utc).isoformat(),
                local_main=head,
                remote_main=remote,
                evaluation_observations=0,
                freeze_sha256=file_hash(OUT / "freeze.json"),
            ),
        )
        check()
    else:
        raise ValueError(args)
