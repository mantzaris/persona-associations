"""Write or verify the checksum manifest for the separate Phase 5 release."""

import hashlib
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
out = root / "results/ada_associations_v5"
manifest = out / "checksums.sha256"
if sys.argv[1:] == ["verify"]:
    for v in range(1, 6):
        subprocess.run(
            ["sha256sum", "--quiet", "-c", f"results/ada_associations_v{v}/checksums.sha256"],
            cwd=root,
            check=True,
        )
elif sys.argv[1:] == ["write"]:
    paths = set()
    for pattern in (
        "configs/phase5.json",
        "data/phase5/*",
        "src/phase5/*.py",
        "scripts/phase5*.py",
        "tests/test_phase5*.py",
        "plan/Phase_5*.md",
        "figures/phase5/*",
        "report/phase5/*",
        "report/phase5/generated/*",
        "results/ada_associations_v5/**/*",
    ):
        paths.update(p for p in root.glob(pattern) if p.is_file() and p != manifest)
    manifest.write_text(
        "".join(
            hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.relative_to(root).as_posix() + "\n"
            for p in sorted(paths)
        )
    )
    print("sealed", len(paths), "Phase 5 files")
else:
    raise SystemExit("expected write or verify")
