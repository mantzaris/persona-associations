"""Create the Phase 7 release manifest or verify the independent manifests from all seven phases."""

from hashlib import sha256
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
out = root / "results/ada_associations_v7"
manifest = out / "checksums.sha256"


def verify(n):
    for phase in range(1, n + 1):
        path = f"results/ada_associations_v{phase}/checksums.sha256"
        subprocess.run(["sha256sum", "--quiet", "-c", path], cwd=root, check=True)
        print("Verified phase", phase, flush=True)


if sys.argv[1:] == ["verify"]:
    verify(7)
elif sys.argv[1:] == ["verify-prior"]:
    verify(6)
elif sys.argv[1:] == ["write"]:
    patterns = (
        "configs/phase7*.json",
        "data/phase7/*",
        "src/phase7/*.py",
        "scripts/phase7*.py",
        "scripts/Phase7*.java",
        "tests/test_phase7*.py",
        "plan/Phase_7*.md",
        "figures/phase7/*",
        "report/phase7/*",
        "report/phase7/generated/*",
        "results/ada_associations_v7/**/*",
    )
    files = sorted(
        {
            p
            for pattern in patterns
            for p in root.glob(pattern)
            if p.is_file() and p != manifest
        }
    )
    manifest.write_text(
        "".join(
            sha256(p.read_bytes()).hexdigest()
            + "  "
            + p.relative_to(root).as_posix()
            + "\n"
            for p in files
        )
    )
    print("Sealed", len(files), "Phase 7 entries")
else:
    raise SystemExit("Specify verify, verify-prior or write")
