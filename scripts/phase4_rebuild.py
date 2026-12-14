"""Rebuild the released Phase 4 scientific and publication outputs in a fresh model-free archive."""

import hashlib, json, os, subprocess, tarfile, tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = Path("results/ada_associations_v4")
doc = Path("report/phase4")
fig = Path("figures/phase4")


def git(*a):
    return subprocess.check_output(["git", *a], cwd=root, text=True).strip()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


assert git("branch", "--show-current") == "main"
rev = git("rev-parse", "HEAD")
cache = root / ".local/phase4/rebuilds"
cache.mkdir(parents=True, exist_ok=True)
base = Path(tempfile.mkdtemp(dir=cache, prefix=rev[:10] + "-"))
dst = base / "tree"
dst.mkdir()
tarpath = base / "source.tar"
subprocess.run(["git", "archive", "--format=tar", "-o", tarpath, rev], cwd=root, check=True)
table_names = """calibration.json theory_checks.json development_contracts.json findings.json family_estimates.csv cue_estimates.csv temporal_estimates.csv exposure_controls.csv
forecast_errors.csv.gz forecast_coordinates.csv.gz independent_verification.json independent_hypotheses.json rank_verification.json sampling_families.csv adaptive_coverage.json
full_dictionary_pairs.csv cases.json secondary_findings.json figure_catalog.json network_diagnostics.json architecture_pairs.json
conditional_probabilities.csv dictionary_method_audit.csv joint_coordinates.csv cue_distribution_bounds.csv.gz history_controls.csv secondary_probability_audit.csv pdf_audit.json""".split()
targets = {out / n for n in table_names}
expected = {}
for n in ("Phase_4_Experimental_Report.pdf", "Phase_4_Network_Atlas.pdf", "Phase_4_Network_Atlas.tex"):
    targets.add(doc / n)
with tarfile.open(tarpath) as tar:
    for item in tar:
        p = Path(item.name)
        if item.isfile() and (
            fig in p.parents
            and p.suffix in (".svg", ".pdf", ".md")
            or out / "networks" in p.parents
            or out / "fits" in p.parents
            or doc / "generated" in p.parents
            or p
            in (
                out / "access_estimates.csv",
                out / "factual_exclusions.csv",
                out / "exposure_directions.csv",
                out / "temporal_model_profiles.csv",
            )
        ):
            targets.add(p)
        if p in targets:
            expected[p] = hashlib.sha256(tar.extractfile(item).read()).hexdigest()
        elif p not in (
            out / "rebuild_receipt.json",
            out / "pdf_inspection.json",
            out / "checksums.sha256",
        ):
            tar.extract(item, dst, filter="data")
assert set(expected) == targets and not any((dst / p).exists() for p in targets)
assert not (dst / ".git").exists() and not (dst / ".local/models").exists()
env = {
    **os.environ,
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "GEPHI_TOOLKIT_JAR": str(root / ".local/phase2/gephi-toolkit-0.10.1-all.jar"),
    "MPLCONFIGDIR": str(base / "mpl"),
    "PYTHONPATH": str(root / ".local/python"),
}
py = root / ".venv/bin/python"


def call(c):
    print(" ".join(map(str, c)), flush=True)
    subprocess.run(c, cwd=dst, env=env, check=True)


for phase in (1, 2, 3):
    call(["sha256sum", "--quiet", "-c", f"results/ada_associations_v{phase}/checksums.sha256"])
call([py, "-m", "unittest", "discover", "-s", "tests"])
for cmd in (
    [py, "scripts/phase4.py", "theory"],
    [py, "scripts/phase4_contracts.py", "development"],
    [py, "scripts/phase4.py", "calibrate"],
    [py, "scripts/phase4.py", "analysis"],
    [py, "scripts/phase4_contracts.py", "evaluation"],
    [py, "scripts/phase4.py", "audit"],
    [py, "scripts/phase4.py", "atlas"],
    [py, "scripts/phase4_gephi.py"],
    [py, "scripts/phase4_report.py"],
    ["make", "-C", "report/phase4"],
    [py, "scripts/phase4_pdf_audit.py"],
):
    call(cmd)
bad = [str(p) for p, h in sorted(expected.items()) if not (dst / p).is_file() or sha(dst / p) != h]
locked = json.loads((dst / out / "freeze.json").read_text())
opened = json.loads((dst / out / "heldout_open.json").read_text())
assert locked["heldout_observations"] == opened["prior_heldout_observations"] == 0
assert all(sha(dst / p) == h for p, h in locked["files"].items())
assert (
    opened["local_main"] == opened["remote_main"]
    and opened["freeze_sha256"] == sha(dst / out / "freeze.json")
    and opened["recorded_utc"] >= locked["recorded_utc"]
)
git("merge-base", "--is-ancestor", opened["local_main"], rev)
receipt = dict(
    revision=rev,
    freeze_revision=opened["local_main"],
    registered_inputs_verified=len(locked["files"]),
    compared=len(expected),
    all_derived_removed_at_start=True,
    model_weights_present=False,
    model_network_disabled=True,
    prior_phase_manifests_verified=[1, 2, 3],
    device=json.loads((dst / out / "independent_verification.json").read_text())["device"],
    pdfs={p.name: sha(dst / p) for p in sorted(targets) if p.parent == doc and p.suffix == ".pdf"},
    mismatches=bad,
)
(base / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
if bad:
    raise SystemExit("Scientific archive differs; inspect " + str(base / "verification.json"))
(root / out / "rebuild_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
