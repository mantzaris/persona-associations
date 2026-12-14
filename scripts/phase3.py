"""Run a Phase 3 stage on the verified external GPU."""

import argparse
import fcntl
import importlib
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / ".local/python")]
from persona_associations.device import isolate

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=(
            "audit",
            "discover",
            "frontier",
            "dictionary_mass",
            "panels",
            "review",
            "assay",
            "calibrate",
            "freeze",
            "time",
            "precision",
            "analyze",
            "atlas",
            "controls",
            "contracts",
            "verify",
            "rationale",
        ),
    )
    parser.add_argument("options", nargs="*")
    cmd = parser.parse_args()
    cache = root / ".local/phase3"
    cache.mkdir(parents=True, exist_ok=True)
    with (root / ".local/ada.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        identity = isolate()
        if identity["bus"].lower() != "00000000:2f:00.0":
            raise RuntimeError("Phase 3 expects the verified Thunderbolt PCI endpoint")
        import torch

        with torch.inference_mode():
            module = importlib.import_module("phase3." + cmd.stage)
            module.run(cmd.options, identity)
