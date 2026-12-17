"""Seal or verify the complete Phase 9 release and its preregistered and historical inputs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/ada_associations_v9"
MANIFEST = OUT / "checksums.sha256"
PHASE8 = "00ebd4d805b35e174049c12cc1d2ab4daa87957d"
SOURCES = (
    "configs/phase9*.json", "src/phase9/*.py", "scripts/phase9*.py",
    "tests/test_phase9*.py", "plan/Phase_9*.md", "data/phase9/*",
    "results/ada_associations_v9/**/*", "figures/phase9/*", "report/phase9/**/*",
)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024),b""):
            digest.update(block)
    return digest.hexdigest()


def files():
    return sorted({p.relative_to(ROOT).as_posix() for pattern in SOURCES
                   for p in ROOT.glob(pattern) if p.is_file() and p != MANIFEST})


def check_inputs():
    opening = json.loads((OUT / "opening.json").read_text())
    frozen = json.loads((OUT / "freeze.json").read_text())
    assert opening["local"] == opening["remote"] and opening["fresh_observations"] == 0
    assert opening["freeze_sha256"] == sha(OUT / "freeze.json")
    assert frozen["base"] == PHASE8
    for filename,expected in frozen["operands"].items():
        assert sha(ROOT / filename) == expected,filename
    if (ROOT / ".git").exists():
        subprocess.run(["git","merge-base","--is-ancestor",opening["local"],"HEAD"],cwd=ROOT,check=True)
        for phase in range(1,9):
            filename = f"results/ada_associations_v{phase}/checksums.sha256"
            historical = subprocess.check_output(["git","show",f"{PHASE8}:{filename}"],cwd=ROOT)
            assert (ROOT / filename).read_bytes() == historical,filename
    subprocess.run(["python3","scripts/phase8_seal.py","verify"],cwd=ROOT,check=True)
    print("Verified opening receipt and",len(frozen["operands"]),"registered files",flush=True)


def check_products():
    for name in ("decisions_9.json","inventory.json","checkpoint_identity.json",
                 "interval_verification.json","group_influence.json","pdf_verification.json","visual_review.json",
                 "registration_reconstruction.json","reconstruction.json"):
        assert (OUT / name).is_file(),name
    reconstruction=json.loads((OUT/"reconstruction.json").read_text())
    review=json.loads((OUT/"visual_review.json").read_text())
    assert reconstruction["all_downstream_byte_identical"] is True
    assert reconstruction["visually_reviewed_contact_sheets_reproduced"]==len(review["sheets"])
    for title in ("Experimental_Report","Network_Atlas"):
        path=ROOT/f"report/phase9/Phase_9_{title}.pdf"
        assert sha(path)==review["documents"][path.name],path.name


if __name__ == "__main__":
    if sys.argv[1:] not in (["write"],["verify"]):
        raise SystemExit("Choose write or verify")
    check_inputs()
    check_products()
    names = files()
    if sys.argv[1] == "write":
        content = "".join(f"{sha(ROOT / name)}  {name}\n" for name in names)
        MANIFEST.write_text(content)
        print("Sealed",len(names),"Phase 9 files")
    else:
        listed = [line.split("  ",1)[1] for line in MANIFEST.read_text().splitlines()]
        assert listed == names,"Phase 9 file inventory differs from its sealed manifest"
        subprocess.run(["sha256sum","--quiet","-c",str(MANIFEST)],cwd=ROOT,check=True)
        print("Verified",len(names),"Phase 9 files and all eight preceding releases")
