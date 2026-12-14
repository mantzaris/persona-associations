"""Run the prespecified phase in resumable isolated GPU workers and retain individual errors."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
logs = root / ".local/phase3"
logs.mkdir(parents=True, exist_ok=True)
p = argparse.ArgumentParser()
p.add_argument("batch", choices=("prelock-advice", "prelock-rationale", "heldout", "heldout-advice"))
a = p.parse_args()
if a.batch == "prelock-advice":
    stages = [
        ("controls", m, "advice", split) for split in ("develop", "validate") for m in ("qwen", "phi")
    ]
elif a.batch == "prelock-rationale":
    stages = [("rationale", m, s) for s in ("develop", "validate") for m in ("qwen", "phi")]
elif a.batch == "heldout":
    out = root / "results/ada_associations_v3"
    receipt = out / "heldout_open.json"
    if not receipt.exists():
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        remote = subprocess.check_output(
            ["git", "ls-remote", "origin", "refs/heads/main"], cwd=root, text=True
        ).split()[0]
        locked = subprocess.check_output(
            ["git", "show", "HEAD:results/ada_associations_v3/freeze_receipt.json"], cwd=root
        )
        assert head == remote and locked == (out / "freeze_receipt.json").read_bytes()
        assert not list(out.glob("assay/*/P1[2-9]*.json")) and not list(out.glob("assay/*/P2*.json"))
        with receipt.open("x") as f:
            json.dump(
                dict(
                    recorded_utc=datetime.now(timezone.utc).isoformat(),
                    local_main=head,
                    remote_main=remote,
                    prior_heldout_assay_cells=0,
                    lock_sha256=hashlib.sha256(locked).hexdigest(),
                ),
                f,
                indent=2,
            )
            f.write("\n")
    stages = [
        ("assay", "qwen", "evaluate"),
        ("assay", "phi", "evaluate"),
        ("assay", "nemo", "replicate"),
        ("rationale", "qwen", "evaluate"),
        ("rationale", "phi", "evaluate"),
        ("time", "qwen", "evaluate"),
        ("time", "phi", "evaluate"),
        ("time", "nemo", "evaluate"),
        ("controls", "qwen", "large"),
        ("controls", "phi", "large"),
        ("assay", "qwen", "anchors"),
        ("assay", "phi", "anchors"),
        ("assay", "qwen", "controls"),
        ("assay", "phi", "controls"),
        ("controls", "qwen", "frequency"),
        ("controls", "phi", "frequency"),
    ]
else:
    stages = [
        ("controls", m, "advice", split)
        for split in ("develop", "validate", "evaluate")
        for m in ("qwen", "phi")
    ]
errors = []
for args in stages:
    name = "_".join(args)
    log = logs / (name + ".log")
    print("Starting", *args, flush=True)
    with log.open("a") as output:
        result = subprocess.run(
            [sys.executable, "scripts/phase3.py", *args],
            cwd=root,
            stdout=output,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"},
        )
    if result.returncode:
        print("Failed", name, "see", log, flush=True)
        errors.append(name)
    else:
        print("Completed", name, flush=True)
if errors:
    raise SystemExit("Review incomplete stages: " + ", ".join(errors))
