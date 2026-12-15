"""Run registered model acquisition first, then supplementary experiments on the fixed cohorts."""

from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]


def run(*args):
    print("Evaluation stage", *args, flush=True)
    subprocess.run(
        [str(root / ".venv/bin/python"), "scripts/phase6.py", *args], cwd=root, check=True
    )


if __name__ == "__main__":
    assert (root / "results/ada_associations_v6/heldout_open.json").exists()
    for model in ("qwen", "phi"):
        run("assay", model, "core", "evaluation")
        run("precision", model, "N032")
    run("inference")
    run("audit")
    for model in ("qwen", "phi"):
        run("assay", model, "within", "evaluation")
        run("assay", model, "lags", "evaluation")
        run("sampling_validation", model, "N032")
    for stage in (
        "network_stats",
        "robustness",
        "temporal",
        "finite",
        "controls",
        "covariates",
        "mesoscale",
        "coverage",
        "integrity",
        "networks",
        "diagrams",
        "local_plates",
        "charts",
    ):
        run(stage)
    subprocess.run([sys.executable, "scripts/phase6_gephi.py"], cwd=root, check=True)
    run("reporting")
    subprocess.run(["make", "-C", "report/phase6"], cwd=root, check=True)
    subprocess.run(
        [str(root / ".venv/bin/python"), "scripts/phase6_pdf_audit.py", "--record"],
        cwd=root,
        check=True,
    )
