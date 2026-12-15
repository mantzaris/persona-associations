"""Prepare outcome-blind material from the fixed pool; no subject measurements here."""
from pathlib import Path
import subprocess
root=Path(__file__).resolve().parents[1]
for stage in (("roster",),("cards","nemo"),("cards","small"),("writer","qwen"),("writer","phi"),("assemble",)):
    subprocess.run([root/".venv/bin/python","scripts/phase7.py","material",*stage],cwd=root,check=True)
