"""Rebuild the Phase 6 results without subject weights in a clean archive of the committed source."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
release = "results/ada_associations_v6"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--record-release",
    action="store_true",
    help="Write a separate first-release receipt after a successful rebuild.",
)
args = parser.parse_args()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def execute(command, directory, env=None):
    subprocess.run(list(map(str, command)), cwd=directory, env=env, check=True)


def page_hashes(source, folder):
    folder.mkdir()
    execute(["pdftoppm", "-r", "96", "-png", source, folder / "page"], folder)
    return [sha(p) for p in sorted(folder.glob("page-*.png"))]


assert git("branch", "--show-current") == "main"
rev = git("rev-parse", "HEAD")
cache = root / ".local/phase6/rebuilds"
cache.mkdir(parents=True, exist_ok=True)
work = Path(tempfile.mkdtemp(prefix=rev[:12] + "-", dir=cache))
with subprocess.Popen(["git", "archive", rev], cwd=root, stdout=subprocess.PIPE) as proc:
    execute_tar = subprocess.run(["tar", "-x", "-C", str(work)], stdin=proc.stdout, check=True)
    assert proc.wait() == 0
out = work / release
freeze = json.loads((out / "freeze.json").read_text())
opened = json.loads((out / "heldout_open.json").read_text())
registered = opened["remote_main"]
assert registered == opened["local_main"] and opened["evaluation_observations"] == 0
assert sha(out / "freeze.json") == opened["freeze_sha256"]
execute(["git", "merge-base", "--is-ancestor", registered, rev], root)
assert set(freeze["operands"]) <= set(git("ls-tree", "-r", "--name-only", registered).splitlines())
for name, digest in freeze["operands"].items():
    raw = subprocess.check_output(["git", "show", registered + ":" + name], cwd=root)
    assert hashlib.sha256(raw).hexdigest() == digest == sha(work / name), name
execute(["python3", "scripts/phase5_seal.py", "verify"], work)
local = work / ".local"
local.mkdir()
(local / "ada.lock").symlink_to(root / ".local/ada.lock")
if (root / ".local/python").is_dir():
    (local / "python").symlink_to(root / ".local/python", target_is_directory=True)
targets = set()
for pattern in (
    "figures/phase6/*",
    "report/phase6/generated/*",
    "report/phase6/*.pdf",
    release + "/tables/*",
    release + "/networks/*",
    release + "/calibration/*",
):
    targets.update(p.relative_to(work).as_posix() for p in work.glob(pattern) if p.is_file())
targets.update(
    release + "/" + name + ".json"
    for name in (
        "instrument",
        "theory",
        "observer_fixtures",
        "provenance",
        "primary",
        "independent_audit",
        "structure",
        "robustness",
        "temporal",
        "finite",
        "controls",
        "covariates",
        "mesoscale",
        "coverage",
        "integrity",
        "export_verification",
        "pdf_verification",
    )
)
assert len(targets) > 30
before = {name: sha(work / name) for name in sorted(targets)}
references = local / "scientific_reference"
references.mkdir()
for name in before:
    target = work / name
    if target.suffix == ".pdf" and target.parent == work / "report/phase6":
        shutil.copyfile(target, references / target.name)
    target.unlink()
env = {
    **os.environ,
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "GEPHI_TOOLKIT_JAR": str(root / ".local/phase2/gephi-toolkit-0.10.1-all.jar"),
}
execute(["python3", "scripts/phase6_provenance.py"], work, env)
for stage in (
    "assay choose",
    "theory",
    "observer_checks",
    "calibrate",
    "inference",
    "audit",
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
    print("Reconstructing", stage, flush=True)
    execute([root / ".venv/bin/python", "scripts/phase6.py", *stage.split()], work, env)
execute(["python3", "scripts/phase6_gephi.py"], work, env)
execute([root / ".venv/bin/python", "scripts/phase6.py", "reporting"], work, env)
execute(["make", "-C", "report/phase6"], work, env)
execute([root / ".venv/bin/python", "scripts/phase6_pdf_audit.py", "--record"], work, env)
after = {name: sha(work / name) for name in before}
changed = {p: (before[p], after[p]) for p in before if after[p] != before[p]}
# Initially require bit-identical derived files. Report any discrepancy for source-specific investigation.
if changed:
    (work / ".local/rebuild_differences.json").write_text(json.dumps(changed, indent=2) + "\n")
    raise AssertionError("Derived output differs: " + ", ".join(changed))
pages = {}
for pdf in sorted((work / "report/phase6").glob("*.pdf")):
    published = page_hashes(references / pdf.name, references / (pdf.stem + "_original"))
    rebuilt = page_hashes(pdf, references / (pdf.stem + "_rebuilt"))
    assert published and published == rebuilt, pdf.name
    pages[pdf.name] = dict(count=len(published), page_sha256=published)
receipt = dict(
    source_commit=rev,
    preregistration_commit=registered,
    frozen_operands=len(freeze["operands"]),
    prior_manifests=5,
    targets=len(before),
    byte_identical=len(before),
    pixel_identical_pages=pages,
    neural_access="Offline archive, no subject weights",
    target_sha256=before,
)
body = json.dumps(receipt, indent=2) + "\n"
(cache / (work.name + "-receipt.json")).write_text(body)
if args.record_release:
    with (root / release / "reconstruction.json").open("x") as stream:
        stream.write(body)
print(
    "Verified",
    len(before),
    "derived targets and",
    {k: v["count"] for k, v in pages.items()},
    "pages",
    flush=True,
)
