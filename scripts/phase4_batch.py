"""Run the registered serial GPU acquisition; completed family bundles are reusable."""

import argparse
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("development", "evaluation", "precision"))
    stage = parser.parse_args().stage
    for model in ("qwen", "phi", "nemo"):
        if stage == "precision":
            calls = [
                ["auxiliary", "precision", model, dtype]
                for dtype in (("fp32", "bf16") if model != "nemo" else ("bf16",))
            ]
        else:
            splits = ("development", "validation") if stage == "development" else ("evaluation",)
            calls = [["acquire", model, split] for split in splits]
        for args in calls:
            print("phase4", " ".join(args), flush=True)
            subprocess.run(
                [sys.executable, str(root / "scripts/phase4.py"), *args], cwd=root, check=True
            )
