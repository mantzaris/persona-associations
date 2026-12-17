"""Produce all downstream independent evidence and publication assets from retained measurements."""
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parents[1];out=root/"results/ada_associations_v9"
env={**os.environ,"SOURCE_DATE_EPOCH":"1797379200","TZ":"UTC"}
def call(*args):
    subprocess.run([sys.executable,*args],check=True,cwd=root,env=env)
def scientific(mod,*args):call("scripts/phase9.py",mod,*args)
if __name__=="__main__":
    if "--compute" in sys.argv:
        if "--rescore" in sys.argv or not (out/"decisions_9.json").exists():
            for mod in ("observation","templates","audit"):scientific(mod,"9")
        for mod in ("modes","controls","identification","networks","interpret"):scientific(mod,"9")
        for mod in ("interval_check","influence","extensions","inventory","cases","exports"):scientific(mod)
    if "--render" in sys.argv:
        call("scripts/phase9_gephi.py");call("scripts/phase9_figures.py");call("scripts/phase9_reports.py");call("scripts/phase9_pdf_audit.py")
