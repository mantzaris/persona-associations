"""Main-only prospective registration and first-opening records."""

from datetime import datetime, timezone
import subprocess
from .common import *


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def forbid_outcomes():
    assert not (OUT / "findings.json").exists()
    for model in ("qwen", "phi", "nemo"):
        assert not any((OUT / "cohorts" / model).glob("F[1-4][0-9].*"))
        assert not any((CACHE / "restart").glob("*/" + model + "/F[1-4][0-9]/*"))
    assert git("branch", "--show-current") == "main"


def files():
    sources = "__init__ common material design engine panel acquisition secondary statistics cohort features forecasts study theory mechanism registration".split()
    items = [ROOT / "src/phase4" / (n + ".py") for n in sources]
    items += [
        ROOT / "scripts" / n
        for n in ("phase4.py", "phase4_batch.py", "phase4_contracts.py", "phase4_material_check.py")
    ]
    items += [
        ROOT / "configs/phase4.json",
        *sorted(DATA.glob("*.json")),
        *sorted((ROOT / "plan").glob("Phase_4_*.md")),
    ]
    items += [
        OUT / "panel.json",
        OUT / "calibration.json",
        OUT / "material_audit.json",
        OUT / "development_contracts.json",
        OUT / "history_features.json",
        OUT / "history_features.npz",
        OUT / "theory_checks.json",
        PRIOR / "vocabulary.json",
        PRIOR / "rebuild_receipt.json",
    ]
    for m in ("qwen", "phi", "nemo"):
        items.extend((OUT / "fits" / (m + ".npz"), OUT / f"event_delta_{m}.json"))
        for d in ("development", "validation"):
            for f in families(d, m):
                items.extend((OUT / "cohorts" / m / (f["id"] + ext) for ext in (".json", ".npz")))
        for prec in ("fp32", "bf16") if m != "nemo" else ("bf16",):
            items.extend(OUT / "precision" / (f"{m}_{prec}" + ext) for ext in (".json", ".npz"))
        if m != "nemo":
            items.extend(OUT / "access" / m / ("validation_F00" + ext) for ext in (".json", ".npz"))
            items.extend(OUT / (f"panel_{m}" + ext) for ext in (".json", ".npz"))
    return {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(set(items))}


def freeze(args, device):
    forbid_outcomes()
    if (OUT / "freeze.json").exists():
        assert read(OUT / "freeze.json")["files"] == files()
        return
    c = read(OUT / "calibration.json")
    plan = ROOT / "plan/Phase_4_Protocol.md"
    s = plan.read_text()
    assert "## Frozen calibration receipt" not in s
    s += "\n## Frozen calibration receipt\n\n"
    s += "| Architecture | Exact eligible development / validation families | Numerical allowance for the primary TV excess | Selected schedule and checkpoint forecasts | Development-sensitive cues |\n|---|---|---:|---|---|\n"
    for m, info in c["models"].items():
        choice = info["forecast"]["selected"]
        s += f"| {m} | {info['dev_exact']}/{info['development']} and {info['val_exact']}/{info['validation']} | {info['precision']['allowance']:.8f} | {choice['schedule']} and {choice['checkpoint']} | {', '.join(info['sensitive_cues'])} |\n"
    s += (
        "\nThe 32-family sign test uses "
        + str(next(r["holms_first_critical_wins"] for r in c["power"] if r["n"] == 32))
        + " positive families for the first Holm threshold. Power estimates, interval precision and validation losses are in calibration.json. The six-cue common menus use complete probabilities of the listed native surface variants plus the model's message terminator. Histories use the first eight NeMo cases and the even-numbered evaluation families for the dense time course. Each temporal trajectory has all eight neutral lags. Additional duration, related-suffix and alternate-probe comparisons use every fourth evaluation family. Selected square networks and unrestricted draws are secondary. In the adaptive audit each cue starts at its development-selected menu. Rank remaining 1,614-word candidates by the probability of their first-token union, then take additional budgets of 16, 32, 64 and 128 while residual mass exceeds 0.20. Independently score the complete original dictionary for key and chef in both orders of the first two evaluation families. Four prospectively assigned example families receive all twelve illustrated cues. The first eight families receive eight independent temperature-one draws per primary cue, wording and blocked order.\n"
    )
    plan.write_text(s)
    record = dict(
        recorded_utc=now(),
        previous_revision=git("rev-parse", "HEAD"),
        heldout_observations=0,
        registry_counts={"development": 6, "validation": 4, "heldout": 32},
        files=files(),
        device=device["device"],
        subject_revisions=CFG["models"],
    )
    put(OUT / "freeze.json", record)
    print("frozen", len(record["files"]), "files", record["recorded_utc"])


def open(args, device):
    if (OUT / "heldout_open.json").exists():
        check_open()
        return
    forbid_outcomes()
    f = read(OUT / "freeze.json")
    assert f["files"] == files()
    local = git("rev-parse", "HEAD")
    remote = git("ls-remote", "origin", "refs/heads/main").split()[0]
    receipt_path = str((OUT / "freeze.json").relative_to(ROOT))
    assert (
        local == remote
        and git("show", local + ":" + receipt_path) == (OUT / "freeze.json").read_text().strip()
    )
    tracked = set(git("ls-tree", "-r", "--name-only", local).splitlines())
    assert set(f["files"]) <= tracked
    for rel in f["files"]:
        assert subprocess.run(["git", "diff", "--quiet", local, "--", rel], cwd=ROOT).returncode == 0
    put(
        OUT / "heldout_open.json",
        dict(
            recorded_utc=now(),
            local_main=local,
            remote_main=remote,
            prior_heldout_observations=0,
            freeze_sha256=file_hash(OUT / "freeze.json"),
        ),
    )
    print("held-out opening verified at", local)


def check_open():
    a = read(OUT / "heldout_open.json")
    f = read(OUT / "freeze.json")
    assert (
        a["local_main"] == a["remote_main"]
        and a["prior_heldout_observations"] == f["heldout_observations"] == 0
    )
    assert a["recorded_utc"] >= f["recorded_utc"] and a["freeze_sha256"] == file_hash(
        OUT / "freeze.json"
    )
    assert all(file_hash(ROOT / rel) == sha for rel, sha in f["files"].items())
    assert git("branch", "--show-current") == "main"
    subprocess.run(["git", "merge-base", "--is-ancestor", a["local_main"], "HEAD"], cwd=ROOT, check=True)
