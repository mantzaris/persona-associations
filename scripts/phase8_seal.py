"""Commit-friendly release manifest. Earlier phase manifests stay immutable."""
import hashlib
from pathlib import Path
import subprocess
import sys
root=Path(__file__).resolve().parents[1]
out=root/"results/ada_associations_v8";seal=out/"checksums.sha256"
if sys.argv[1:]==["write"]:
    pats=("configs/phase8*.json","src/phase8/*.py","scripts/phase8*.py","scripts/Phase8*.java","tests/test_phase8*.py",
          "plan/Phase_8*.md","data/phase8/*","results/ada_associations_v8/**/*","figures/phase8/*","report/phase8/**/*")
    paths=sorted({p for pat in pats for p in root.glob(pat) if p.is_file() and p!=seal})
    seal.write_text("".join(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.relative_to(root).as_posix()+"\n" for p in paths))
    print("Sealed",len(paths),"Phase 8 paths")
elif sys.argv[1:]==["verify"]:
    subprocess.run(["python3","scripts/phase7_seal.py","verify"],cwd=root,check=True)
    subprocess.run(["sha256sum","--quiet","-c",str(seal)],cwd=root,check=True)
    print("Verified Phase 8")
else:raise SystemExit("Use write or verify")
