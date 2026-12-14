"""Independently regenerate tables, figures and reports from a clean committed archive."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--record-release",
    action="store_true",
    help="Write the first official receipt in the release directory as well as the local rebuild receipt.",
)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
prefix = "results/ada_associations_v5/"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


assert git("branch", "--show-current") == "main"
rev = git("rev-parse", "HEAD")
cache = root / ".local/phase5/rebuilds"
cache.mkdir(parents=True, exist_ok=True)
work = Path(tempfile.mkdtemp(prefix=rev[:12] + "-", dir=cache))
with subprocess.Popen(
    ["git", "archive", rev], cwd=root, stdout=subprocess.PIPE
) as proc:
    subprocess.run(["tar", "-x", "-C", str(work)], stdin=proc.stdout, check=True)
    assert proc.wait() == 0
freeze_file = work / prefix / "freeze.json"
freeze = json.loads(freeze_file.read_text())
opening = json.loads((work / prefix / "heldout_open.json").read_text())
assert (
    opening["local_main"] == opening["remote_main"]
    and opening["prior_evaluation_observations"] == 0
)
assert sha(freeze_file) == opening["freeze_sha256"]
subprocess.run(
    ["git", "merge-base", "--is-ancestor", opening["remote_main"], rev],
    cwd=root,
    check=True,
)
assert set(freeze["operands"]) <= set(
    git("ls-tree", "-r", "--name-only", opening["remote_main"]).splitlines()
)
for p, digest in freeze["operands"].items():
    assert sha(work / p) == digest, p
    blob = subprocess.check_output(
        ["git", "show", opening["remote_main"] + ":" + p], cwd=root
    )
    assert hashlib.sha256(blob).hexdigest() == digest, p
tmp = work / ".local"
tmp.mkdir()
(tmp / "ada.lock").symlink_to(root / ".local/ada.lock")
if (root / ".local/python").is_dir():
    (tmp / "python").symlink_to(root / ".local/python", target_is_directory=True)
targets = set()
for pat in (
    "figures/phase5/*",
    "report/phase5/generated/*.tex",
    "report/phase5/*.pdf",
    prefix + "tables/*",
    prefix + "networks/*",
):
    targets.update(str(p.relative_to(work)) for p in work.glob(pat) if p.is_file())
targets.update(
    prefix + k
    for k in (
        "theory.json",
        "discovery/families.csv",
        "discovery/edges.csv.gz",
        "discovery/verification.json",
        "battery/menus.json",
        "battery/selection.json",
        "primary.json",
        "secondary.json",
        "control_checks.json",
        "cue_properties.json",
        "independent_audit.json",
        "coverage.json",
        "architecture_geometry.json",
        "provenance.json",
        "calibration/weights.npz",
        "calibration/fit.json",
    )
)
assert targets and all((work / p).is_file() for p in targets)
before = {p: sha(work / p) for p in sorted(targets)}
volatile = {
    prefix + name
    for name in ("theory.json", "discovery/verification.json", "independent_audit.json", "calibration/fit.json")
}
community_tables = {"discovery/families.csv", "tables/families.csv"}
community_reference = tmp / "phase5/reconstruction_reference"
for table in community_tables:
    target = community_reference / table
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(work / prefix / table, target)
recorded_device_outputs = {p: json.loads((work / p).read_text()) for p in volatile}
recorded_pdfs = {p.name: p.read_bytes() for p in (work / "report/phase5").glob("*.pdf")}
for p in sorted(targets):
    (work / p).unlink()
env = {
    **os.environ,
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "GEPHI_TOOLKIT_JAR": str(root / ".local/phase2/gephi-toolkit-0.10.1-all.jar"),
}
subprocess.run(
    ["python3", "scripts/phase5_provenance.py"], cwd=work, env=env, check=True
)
for job in (
    "discovery",
    "theory",
    "battery merge",
    "battery select",
    "calibration",
    "inference",
    "transfer_audit",
    "secondary",
    "rebuild_communities",
    "diagnostics",
    "controls",
    "audit",
    "coverage",
    "networks",
    "figures",
    "plates",
    "reporting",
):
    print("reconstructing", job, flush=True)
    subprocess.run(
        [str(root / ".venv/bin/python"), "scripts/phase5.py", *job.split()],
        cwd=work,
        env=env,
        check=True,
    )
subprocess.run(["python3", "scripts/phase5_gephi.py"], cwd=work, env=env, check=True)
subprocess.run(["make", "-C", "report/phase5"], cwd=work, env=env, check=True)
after = {p: sha(work / p) if (work / p).is_file() else None for p in before}
changed = [p for p in before if before[p] != after[p]]


def strip_device(x):
    if isinstance(x, dict):
        return {k: strip_device(v) for k, v in x.items() if k != "free_at_launch_mib"}
    if isinstance(x, list):
        return [strip_device(v) for v in x]
    return x


community_validation = json.loads((tmp / "phase5/reconstruction_communities.json").read_text())
assert set(community_validation) == community_tables
device_only = []
community_differences = []
for p in changed:
    if p.removeprefix(prefix) in community_tables:
        assert community_validation[p.removeprefix(prefix)]["changed_values"] > 0, p
        community_differences.append(p)
        continue
    assert p in volatile, (p, before[p], after[p])
    rebuilt = strip_device(json.loads((work / p).read_text()))
    published = strip_device(recorded_device_outputs[p])
    if published == rebuilt:
        device_only.append(p)
        continue
    # The earlier illustrative cases repeat the community column from the audited CSV.
    assert p == prefix + "discovery/verification.json", p
    for version, table in (
        (published, community_reference / "discovery/families.csv"),
        (rebuilt, work / prefix / "discovery/families.csv"),
    ):
        with table.open(newline="") as stream:
            scores = {(r["model"], r["family"]): float(r["community"]) for r in csv.DictReader(stream)}
        for case in version["cases"].values():
            record = case["summary"]
            assert record.pop("community") == scores[record["model"], record["family"]]
    assert published == rebuilt, p
    community_differences.append(p)
# Direct page-pixel hashes compare the full figures and typography of the two independently built documents.
pages = {}
for pdf in sorted((work / "report/phase5").glob("*.pdf")):
    base = cache / (work.name + "-" + pdf.stem)
    base.mkdir()
    original_pdf = base / "committed.pdf"
    original_pdf.write_bytes(recorded_pdfs[pdf.name])
    pairs = []
    for role, source in (
        ("original", original_pdf),
        ("rebuilt", pdf),
    ):
        path = base / role
        path.mkdir()
        subprocess.run(
            ["pdftoppm", "-r", "72", "-png", str(source), str(path / "page")],
            check=True,
        )
        pairs.append([sha(p) for p in sorted(path.glob("page-*.png"))])
    assert pairs[0] == pairs[1] and pairs[0], pdf.name
    pages[pdf.name] = len(pairs[0])
for v in range(1, 5):
    subprocess.run(
        [
            "sha256sum",
            "--quiet",
            "-c",
            f"results/ada_associations_v{v}/checksums.sha256",
        ],
        cwd=work,
        check=True,
    )
receipt = dict(
    source_commit=rev,
    targets=len(before),
    byte_identical=len(before) - len(changed),
    volatile_device_only=device_only,
    community_roundoff_files=community_differences,
    community_validation=community_validation,
    rebuilt_sha256_for_changed_targets={p: after[p] for p in changed},
    pixel_identical_pages=pages,
    prior_manifests=4,
    frozen_inputs_locally_and_at_registration=len(freeze["operands"]),
    preregistration_commit=opening["remote_main"],
    network_model_access="offline, weights absent",
    target_sha256=before,
)
serialized = json.dumps(receipt, indent=2) + "\n"
local_receipt = cache / (work.name + "-receipt.json")
local_receipt.write_text(serialized)
if args.record_release:
    with (root / prefix / "reconstruction.json").open("x") as stream:
        stream.write(serialized)
print("receipt", local_receipt, flush=True)
print("verified", len(before), "targets", pages, flush=True)
