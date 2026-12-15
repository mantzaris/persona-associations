"""Run the remaining development stages after the writers and vocabulary pilots finish."""

from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
py = root / ".venv/bin/python"


def run(*args):
    print("Development stage", *args, flush=True)
    subprocess.run([str(py), "scripts/phase6.py", *args], check=True, cwd=root)


if __name__ == "__main__":
    required = [
        root / "data/phase6/families.json",
        root / "results/ada_associations_v6/instrument.json",
    ]
    assert all(p.is_file() for p in required)
    subprocess.run([sys.executable, "scripts/phase6_provenance.py"], cwd=root, check=True)
    run("covariates", "lexical")
    run("theory")
    run("text_features")
    for m in ("qwen", "phi"):
        run("screen", m)
    run("observer_checks")
    for m in ("qwen", "phi"):
        for split in ("development", "validation"):
            run("assay", m, "core", split)
        run("precision", m, "N000")
        run("sampling_validation", m, "N016")
    run("calibrate")
