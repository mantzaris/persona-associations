"""Run registered model acquisition first, then supplementary experiments on the fixed cohorts."""

import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]


def run(*args):
    print("Evaluation stage", *args, flush=True)
    subprocess.run(
        [str(root / ".venv/bin/python"), "scripts/phase6.py", *args], cwd=root, check=True
    )


def assigned_measurement(stage, model):
    lane = "sampling" if stage == "sampling_validation" else "precision"
    path = root / "results/ada_associations_v6" / lane / model / "N032"
    if path.with_suffix(".json").is_file() and path.with_suffix(".npz").is_file():
        saved = json.loads(path.with_suffix(".json").read_text())
        assert saved["device"]["device_id"] == "02fceae24e39"
        if lane == "sampling":
            assert (
                saved["family"] == "N032" and saved["model"] == model and len(saved["rows"]) == 512
            )
        else:
            assert (
                max(saved[k] for k in ("full_group_error", "direct_error", "repeat_error")) < 0.0003
            )
        print("Verified completed measurement", stage, model, flush=True)
        return
    run(stage, model, "N032")


if __name__ == "__main__":
    assert (root / "results/ada_associations_v6/heldout_open.json").exists()
    for model in ("qwen", "phi"):
        run("assay", model, "core", "evaluation")
        assigned_measurement("precision", model)
    run("inference")
    run("audit")
    for model in ("qwen", "phi"):
        run("assay", model, "within", "evaluation")
        run("assay", model, "lags", "evaluation")
        assigned_measurement("sampling_validation", model)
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
