"""Generate the Phase 9 manifest, or verify it and all eight immutable earlier releases."""
from pathlib import Path
import hashlib
import subprocess
import sys

root=Path(__file__).resolve().parents[1];receipt=root/"results/ada_associations_v9/checksums.sha256"
if sys.argv[1:]==["write"]:
    pats=("configs/phase9*.json","src/phase9/*.py","scripts/phase9*.py","tests/test_phase9*.py","plan/Phase_9*.md","data/phase9/*",
          "results/ada_associations_v9/**/*","figures/phase9/*","report/phase9/**/*")
    paths=sorted({p for pat in pats for p in root.glob(pat) if p.is_file() and p!=receipt})
    receipt.write_text("".join(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.relative_to(root).as_posix()+"\n" for p in paths))
    print("Sealed",len(paths),"Phase 9 files")
elif sys.argv[1:]==["verify"]:
    subprocess.run(["python3","scripts/phase8_seal.py","verify"],cwd=root,check=True)
    subprocess.run(["sha256sum","--quiet","-c",str(receipt)],cwd=root,check=True)
    print("Verified Phase 9")
else:raise SystemExit("Choose write or verify")
