"""Seal release inputs and artifacts, retaining the independent rebuild receipt outside its own digest."""

import hashlib
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
out = root / "results/ada_associations_v3"
last = out / "checksums.sha256"
if subprocess.check_output(["git", "branch", "--show-current"], cwd=root, text=True).strip() != "main":
    raise RuntimeError("Expected main")
paths = []
for tree in ("src/phase3", "results/ada_associations_v3", "figures/phase3", "report/phase3"):
    for p in (root / tree).rglob("*"):
        if (
            p.is_file()
            and not {"__pycache__", "build"} & set(p.relative_to(root / tree).parts)
            and p not in (last, out / "rebuild_receipt.json")
        ):
            paths.append(p)
paths.extend((root / "scripts").glob("phase3*.py"))
paths.extend((root / "plan").glob("Phase_3_*.md"))
paths.extend(
    (
        root / "configs/phase3.json",
        root / "scripts/GephiAudit.java",
        root / "scripts/Phase3GephiPreview.java",
    )
)
lines = [
    hashlib.sha256(p.read_bytes()).hexdigest() + "  " + str(p.relative_to(root))
    for p in sorted(set(paths))
]
last.write_text("\n".join(lines) + "\n")
print(len(lines), "Phase 3 assets")
