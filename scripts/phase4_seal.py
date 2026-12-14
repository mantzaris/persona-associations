"""Write or verify SHA-256 for every released Phase 4 input, analysis, measurement and artifact."""

import argparse, hashlib, subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / "results/ada_associations_v4"
dst = out / "checksums.sha256"
p = argparse.ArgumentParser()
p.add_argument("action", choices=("write", "verify"))
act = p.parse_args().action
if act == "verify":
    subprocess.run(["sha256sum", "--quiet", "-c", str(dst)], cwd=root, check=True)
else:
    paths = set()
    for d in (
        "src/phase4",
        "data/phase4",
        "figures/phase4",
        "report/phase4",
        "results/ada_associations_v4",
    ):
        for f in (root / d).rglob("*"):
            if f.is_file() and not {"build", "__pycache__"}.intersection(f.parts) and f != dst:
                paths.add(f)
    for glob in ("plan/Phase_4*", "scripts/phase4*.py", "scripts/Phase4*.java", "configs/phase4.json"):
        paths.update(root.glob(glob))
    dst.write_text(
        "".join(
            hashlib.sha256(f.read_bytes()).hexdigest() + "  " + str(f.relative_to(root)) + "\n"
            for f in sorted(paths)
        )
    )
    print(len(paths), "Phase 4 hashes")
