"""Seal the sixth release or verify all six independent checksum manifests."""

import hashlib
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
release = root / "results/ada_associations_v6"
manifest = release / "checksums.sha256"
if sys.argv[1:] == ["verify"]:
    for phase in range(1, 7):
        subprocess.run(
            ["sha256sum", "--quiet", "-c", f"results/ada_associations_v{phase}/checksums.sha256"],
            cwd=root,
            check=True,
        )
elif sys.argv[1:] == ["write"]:
    paths = set()
    for pat in (
        "configs/phase6.json",
        "data/phase6/*",
        "src/phase6/*.py",
        "scripts/phase6*.py",
        "scripts/Phase6*.java",
        "tests/test_phase6*.py",
        "plan/Phase_6*.md",
        "figures/phase6/*",
        "report/phase6/*",
        "report/phase6/generated/*",
        "results/ada_associations_v6/**/*",
    ):
        paths.update(p for p in root.glob(pat) if p.is_file() and p != manifest)
    manifest.write_text(
        "".join(
            hashlib.sha256(p.read_bytes()).hexdigest()
            + "  "
            + p.relative_to(root).as_posix()
            + "\n"
            for p in sorted(paths)
        )
    )
    print("Sealed", len(paths), "Phase 6 entries")
else:
    raise SystemExit("Specify write or verify")
