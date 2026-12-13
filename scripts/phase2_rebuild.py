"""Reconstruct the release in an isolated git archive without model weights or derived targets."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

root = Path(__file__).resolve().parents[1]
res = Path("results/ada_associations_v2")
reports = Path("report/phase2")
fig = Path("figures/phase2")


def run(args, cwd, env=None):
    print(" ".join(str(a) for a in args), flush=True)
    subprocess.run(args, cwd=cwd, env=env, check=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
if subprocess.check_output(["git", "branch", "--show-current"], cwd=root, text=True).strip() != "main":
    raise SystemExit("Run from main")
builds = root / ".local/phase2/rebuilds"
builds.mkdir(parents=True, exist_ok=True)
base = Path(tempfile.mkdtemp(prefix=rev[:12] + "-", dir=builds))
archive, dst = base / "release.tar", base / "tree"
dst.mkdir()
run(["git", "archive", "--format=tar", "-o", archive, rev], root)

tables = """family_estimates.csv anchor_effects.csv behavior_comparisons.csv behavior_forecasts.csv
geometry.csv layer_comparisons.csv controls.csv temporal_forecasts.csv.gz temporal_family_losses.csv
temporal_endpoints.csv temporal_paths.csv network_metrics.csv resources.csv
cohort.csv unrestricted.csv analogy_forecasts_qwen.csv analogy_forecasts_phi.csv findings.json supplement.json
atlas_cases.json backbone_summary.json reference_verification.csv reference_cases.json binding_by_arm.csv
binding_balance.json review_sensitivity.json case_readouts.json cached_replay.csv cached_replay_summary.json weight_intervals.json
rewrite_movement.json theory_phase2.json primary_reconstruction.json behavior_losses.json weight_sensitivity.csv panel_mass_by_cue.csv.gz anchor_by_condition.csv""".split()
targets = {res / name for name in tables}
targets.update([reports / "generated/experimental.tex", reports / "generated/atlas.tex",
                reports / "Phase_2_Experimental_Report.pdf", reports / "Phase_2_Network_Atlas.pdf"])
committed_digests = {}
with tarfile.open(archive) as tar:
    for member in tar:
        p = Path(member.name)
        if member.isfile() and ((fig in p.parents and p.suffix in (".svg", ".pdf")) or res / "networks" in p.parents):
            targets.add(p)
        if p in targets:
            with tar.extractfile(member) as source:
                committed_digests[p] = hashlib.sha256(source.read()).hexdigest()
            continue
        if p in (res / "preflight.json", res / "independent_checks.json", res / "rebuild_receipt.json"):
            continue
        tar.extract(member, dst, filter="data")
if set(committed_digests) != targets:
    raise RuntimeError(f"Missing registered targets from archive: {sorted(targets-set(committed_digests))}")
if (dst / ".git").exists() or (dst / ".local/models").exists() or any((dst / p).exists() for p in targets):
    raise RuntimeError("Build tree contains pre-existing derived targets or weights")
py = root / ".venv/bin/python"
env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
       "MPLCONFIGDIR": str(base / "mpl"), "PYTHONPATH": str(root / ".local/python"),
       "GEPHI_TOOLKIT_JAR": str(root / ".local/phase2/gephi-toolkit-0.10.1-all.jar")}
run(["sha256sum", "--quiet", "-c", "results/ada_associations_v1/checksums.sha256"], dst, env)
for args in (("archive",), ("atlas", "legacy")):
    run([py, "scripts/phase2.py", *args], dst, env)
run([py, "-m", "unittest", "discover", "-s", "tests", "-v"], dst, env)
for args in (("analysis",), ("check",), ("atlas",)):
    run([py, "scripts/phase2.py", *args], dst, env)
run([py, "scripts/phase2_primary_replay.py", "--compare"], dst, env)
run([py, "scripts/phase2_supplement.py"], dst, env)
run([py, "scripts/phase2_cache_audit.py", "summarize"], dst, env)
run([py, "scripts/phase2_gephi.py"], dst, env)
run([py, "scripts/phase2_report.py"], dst, env)
run(["make", "-C", "report/phase2", "all"], dst, env)
different = [str(p) for p in sorted(targets) if not (dst/p).is_file() or committed_digests[p] != sha(dst/p)]
execution = json.loads((dst/res/"preflight.json").read_text())["device"]
receipt = dict(revision=rev, tracked_only=True, compared_to="committed Git archive", derived_targets_absent_at_start=True,
               device={k:execution[k] for k in ("device","device_id","bus","nvml_mib")},
               network_disabled_for_models=True, model_weights_present=False, compared=len(targets),
               bitwise_mismatches=different, pdfs={p.name:sha(dst/p) for p in sorted(targets)
               if p.parent == reports and p.suffix == ".pdf"})
result = json.dumps(receipt, indent=2) + "\n"
(base / "verification.json").write_text(result)
print(result, flush=True)
if different:
    raise SystemExit("Rebuild differs. Inspect " + str(base / "verification.json"))
(root / res / "rebuild_receipt.json").write_text(result)
