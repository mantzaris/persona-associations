"""Numerically rebuild and byte-compare a clean committed Phase 3 archive without LLM weights."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

root = Path(__file__).resolve().parents[1]
out = Path("results/ada_associations_v3")
report = Path("report/phase3")
fig = Path("figures/phase3")
rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
assert (
    subprocess.check_output(["git", "branch", "--show-current"], cwd=root, text=True).strip() == "main"
)
cache = root / ".local/phase3/rebuilds"
cache.mkdir(parents=True, exist_ok=True)
base = Path(tempfile.mkdtemp(prefix=rev[:10] + "-", dir=cache))
dst = base / "tree"
dst.mkdir()
archive = base / "source.tar"


def call(cmd, cwd, env=None):
    print(" ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


call(["git", "archive", "--format=tar", "-o", archive, rev], root)
tables = """findings.json order_effects.json score_implementation_audit.json family_estimates.csv geometry_families.csv time_families.csv forecasts.csv.gz
secondary_findings.json atlas_cases.json representation_comparison.csv denominator_diagnostics.csv nested_networks.csv
nested_nodes.csv frontier_summary.json dictionary_mass_summary.json bivariate_forecasts.csv.gz coverage_by_cue.csv nemo_discovery_vocabulary.json empirical_networks.csv independent_verification.json pdf_audit.json""".split()
targets = {out / p for p in tables}
targets.update(
    report / (name + ".pdf") for name in ("Phase_3_Experimental_Report", "Phase_3_Network_Atlas")
)
expected = {}
with tarfile.open(archive) as tar:
    for item in tar:
        p = Path(item.name)
        if item.isfile() and (
            fig in p.parents
            and p.suffix in (".pdf", ".svg")
            or out / "networks" in p.parents
            or report / "generated" in p.parents
        ):
            targets.add(p)
        if p in targets:
            with tar.extractfile(item) as raw:
                expected[p] = hashlib.sha256(raw.read()).hexdigest()
        elif p not in (
            out / "checksums.sha256",
            out / "rebuild_receipt.json",
            out / "pdf_audit.json",
            out / "pdf_inspection.json",
        ):
            tar.extract(item, dst, filter="data")
assert set(expected) == targets and not any((dst / p).exists() for p in targets)
assert not (dst / ".local/models").exists() and not (dst / ".git").exists()
env = {
    **os.environ,
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "MPLCONFIGDIR": str(base / "mpl"),
    "GEPHI_TOOLKIT_JAR": str(root / ".local/phase2/gephi-toolkit-0.10.1-all.jar"),
    "PYTHONPATH": str(root / ".local/python"),
}
py = root / ".venv/bin/python"
for phase in ("v1", "v2"):
    call(["sha256sum", "--quiet", "-c", f"results/ada_associations_{phase}/checksums.sha256"], dst, env)
call([py, "scripts/phase3_square_repair.py", "verify"], dst, env)
for stage in ("analyze", "verify", "atlas"):
    call([py, "scripts/phase3.py", stage], dst, env)
call([py, "scripts/phase3_gephi.py"], dst, env)
call([py, "scripts/phase3_report.py"], dst, env)
call(["make", "-C", "report/phase3"], dst, env)
call([py, "scripts/phase3_pdf_audit.py"], dst, env)
bad = [
    str(p) for p, sha in sorted(expected.items()) if not (dst / p).is_file() or digest(dst / p) != sha
]
locked = json.loads((dst / out / "freeze_receipt.json").read_text())
opened = json.loads((dst / out / "heldout_open.json").read_text())
assert all(digest(dst / rel) == sha for rel, sha in locked["files"].items())
assert locked["heldout_observations"] == opened["prior_heldout_assay_cells"] == 0
assert digest(dst / out / "freeze_receipt.json") == opened["lock_sha256"]
assert opened["local_main"] == opened["remote_main"] and opened["recorded_utc"] >= locked["recorded_utc"]
call(["git", "merge-base", "--is-ancestor", opened["remote_main"], rev], root)
receipt = dict(
    revision=rev,
    registered_inputs_verified=len(locked["files"]),
    verified_opening_revision=opened["remote_main"],
    compared=len(targets),
    all_derived_removed_at_start=True,
    model_weights_present=False,
    network_disabled_for_models=True,
    all_prior_manifests_passed=True,
    original_square_matrix_hashes_recovered=4,
    mismatches=bad,
    device=(json.loads((dst / out / "independent_verification.json").read_text()))["device"],
    pdfs={p.name: digest(dst / p) for p in sorted(targets) if p.parent == report and p.suffix == ".pdf"},
)
(base / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2), flush=True)
if bad:
    raise SystemExit("Archive differs; inspect " + str(base / "verification.json"))
(root / out / "rebuild_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
