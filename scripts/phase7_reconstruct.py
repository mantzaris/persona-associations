"""Rebuild every derived Phase 7 result from a clean archive and compact observations."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
release = "results/ada_associations_v7"
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--record-release", action="store_true")
args = p.parse_args()


def git(*a):
    return subprocess.check_output(["git", *a], cwd=root, text=True).strip()


def run(a, where, env=None):
    subprocess.run(list(map(str, a)), cwd=where, check=True, env=env)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


assert git("branch", "--show-current") == "main"
rev = git("rev-parse", "HEAD")
cache = root / ".local/phase7/rebuilds"
cache.mkdir(parents=True, exist_ok=True)
work = Path(tempfile.mkdtemp(prefix=rev[:10] + "-", dir=cache))
with subprocess.Popen(
    ["git", "archive", rev], cwd=root, stdout=subprocess.PIPE
) as proc:
    subprocess.run(["tar", "-x", "-C", str(work)], stdin=proc.stdout, check=True)
    assert proc.wait() == 0
out = work / release
opening = json.loads((out / "opening.json").read_text())
freeze = json.loads((out / "freeze.json").read_text())
registered = opening["local"]
assert registered == opening["remote"] and opening["observations"] == 0
assert sha(out / "freeze.json") == opening["freeze_sha256"]
run(["git", "merge-base", "--is-ancestor", registered, rev], root)
registered_names = set(git("ls-tree", "-r", "--name-only", registered).splitlines())
paths = list(freeze["operands"])
assert set(paths) <= registered_names
for j in range(0, len(paths), 100):
    run(
        ["git", "diff", "--exit-code", registered, rev, "--", *paths[j : j + 100]], root
    )
for k, v in freeze["operands"].items():
    assert sha(work / k) == v, k
run(["python3", "scripts/phase7_seal.py", "verify-prior"], work)
local = work / ".local"
local.mkdir()
(local / "ada.lock").symlink_to(root / ".local/ada.lock")
(local / "python").symlink_to(root / ".local/python", target_is_directory=True)
(local / "phase5").mkdir()
(local / "phase5/wordnet.zip").symlink_to(root / ".local/phase5/wordnet.zip")
(local / "phase7").mkdir()
(local / "phase7/human").symlink_to(
    root / ".local/phase7/human", target_is_directory=True
)
env = {
    **os.environ,
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "GEPHI_TOOLKIT_JAR": str(root / ".local/phase2/gephi-toolkit-0.10.1-all.jar"),
    "SOURCE_DATE_EPOCH": "1797292800",
    "PYTHONDONTWRITEBYTECODE": "1",
}
py = root / ".venv/bin/python"
targets = set()
for parent in (
    "figures/phase7",
    "report/phase7/generated",
    release + "/observers",
    release + "/population",
    release + "/structure",
    release + "/temporal",
    release + "/networks",
    release + "/quality",
    release + "/tables",
):
    targets.update(
        v
        for v in (work / parent).glob("*")
        if v.is_file() and not v.name.startswith("review_")
    )
targets.update((work / "report/phase7").glob("*.pdf"))
targets.update(
    v
    for v in out.glob("*.json")
    if v.stem not in ("provenance", "freeze", "opening", "reconstruction")
)
before = {x.relative_to(work).as_posix(): sha(x) for x in sorted(targets)}
assert len(before) > 90 and all(
    x in before
    for x in (
        release + "/primary.json",
        release + "/independent.json",
        "report/phase7/Phase_7_Network_Atlas.pdf",
    )
)
reference = local / "published_pdfs"
reference.mkdir()
for k in before:
    obj = work / k
    if obj.parent == work / "report/phase7" and obj.suffix == ".pdf":
        shutil.copyfile(obj, reference / obj.name)
    obj.unlink()
run(["python3", "scripts/phase7_external.py"], work, env)
stages = (
    "acquire instrument",
    "audit",
    "populations",
    "structure",
    "observer",
    "statistics",
    "pilot",
    "quality_replay",
    "mathematics",
    "semantics",
    "historical",
    "mechanisms archive",
    "vocabulary archive",
    "temporal",
    "transfer archive",
    "compression archive",
    "sensitivities archive",
    "efficiency archive",
    "svd_cost archive",
    "bitmatched archive",
    "inference",
    "independent",
    "mechanisms fresh",
    "compression fresh",
    "sensitivities fresh",
    "transfer fresh",
    "vocabulary fresh",
    "efficiency fresh",
    "svd_cost fresh",
    "bitmatched fresh",
    "storage",
    "integrity",
    "networks",
)
for stage in stages:
    print("Rebuilding", stage, flush=True)
    run([py, "scripts/phase7.py", *stage.split()], work, env)
for cmd in (
    [py, "scripts/phase7_plates.py"],
    ["python3", "scripts/phase7_gephi.py"],
    ["python3", "scripts/phase7_atlas.py"],
    ["make", "-C", "report/phase7"],
    [py, "scripts/phase7_pdf_audit.py", "--record"],
):
    run(cmd, work, env)
after = {k: sha(work / k) for k in before}
changed = {
    k: dict(original=before[k], rebuild=v) for k, v in after.items() if before[k] != v
}
if changed:
    (local / "differences.json").write_text(json.dumps(changed, indent=2) + "\n")
    raise AssertionError(
        "Rebuilt bytes differ in "
        + str(len(changed))
        + " files, listed in "
        + str(local / "differences.json")
    )


def pp(pdf, folder):
    folder.mkdir()
    run(["pdftoppm", "-r", "96", "-png", pdf, folder / "page"], folder)
    return [sha(x) for x in sorted(folder.glob("page-*.png"))]


pages = {}
for x in sorted((work / "report/phase7").glob("*.pdf")):
    a = pp(reference / x.name, reference / (x.stem + "_original"))
    b = pp(x, reference / (x.stem + "_rebuilt"))
    assert a and a == b, x
    pages[x.name] = dict(count=len(a), page_sha256=a)
receipt = dict(
    source_commit=rev,
    registration_commit=registered,
    frozen_operands=len(paths),
    prior_manifests=6,
    targets=len(before),
    byte_identical=len(before),
    pixel_identical_pages=pages,
    derived_sha256=before,
    inputs="Clean Git archive; compact subject laws and complements, alternate packing, automated material votes and embedding similarity observations, published reference data. No subject or author weights loaded.",
)
document = json.dumps(receipt, indent=2) + "\n"
(cache / (work.name + "-receipt.json")).write_text(document)
if args.record_release:
    with (root / release / "reconstruction.json").open("x") as h:
        h.write(document)
print(
    "Reproduced",
    len(before),
    "files and",
    sum(x["count"] for x in pages.values()),
    "report pages",
    flush=True,
)
