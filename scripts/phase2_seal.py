"""Write scoped release checksums after both reports and the native validations exist."""
import hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
r=root/"results/ada_associations_v2"
assert all((root/"report/phase2"/f"Phase_2_{s}.pdf").stat().st_size>10000 for s in ("Experimental_Report","Network_Atlas"))
files=[root/"plan/Phase_2_Protocol.md",root/"plan/Phase_2_Codex_Runbook.md",root/"plan/Concept_Association_Networks.pdf",root/"configs/phase2.json"]
for base in (r,root/"figures/phase2",root/"report/phase2",root/"src/phase2"):
    for p in base.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts or "build" in p.parts or p.name=="checksums.sha256":continue
        if "time" in p.relative_to(root).parts and p.name not in ("complete.json","matrices.npz","records.json.gz"):continue
        files.append(p)
files.extend(sorted((root/"scripts").glob("phase2*.py")));files.extend([root/"scripts/GephiAudit.java",root/"tests/test_phase2_contracts.py"])
with (r/"checksums.sha256").open("w") as out:
    for p in sorted(set(files)):
        out.write(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+str(p.relative_to(root))+"\n")
print(len(set(files)),"sealed files")
