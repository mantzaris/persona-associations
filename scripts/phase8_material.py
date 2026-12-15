"""Generate source cards and independent rewrites before measuring any held outcomes."""
from pathlib import Path
import subprocess
root=Path(__file__).resolve().parents[1]
for args in (("roster",),("cards","nemo"),("cards","small"),("writer","qwen"),("writer","phi"),("assemble",),("audit",)):
    subprocess.run([root/".venv/bin/python","scripts/phase8.py","material",*args],cwd=root,check=True)
