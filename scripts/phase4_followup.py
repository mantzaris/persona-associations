"""Run the prespecified secondary acquisition serially after the primary estimates are verified."""

import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
out = root / "results/ada_associations_v4"
if __name__ == "__main__":
    verification = json.loads((out / "independent_verification.json").read_text())
    assert set(verification["models"]) == {"qwen", "phi", "nemo"}
    jobs = [["audit"], *[["mechanism", "evaluate", m] for m in ("qwen", "phi")]]
    for m in ("qwen", "phi", "nemo"):
        jobs.extend([["wide", m, part] for part in ("square", "cases", "coverage")])
        jobs.append(["auxiliary", "sampling", m])
    for args in jobs:
        print("Phase 4", " ".join(args), flush=True)
        subprocess.run([sys.executable, root / "scripts/phase4.py", *args], cwd=root, check=True)
