"""Isolate the physical Ada before importing the experimental implementation."""
import argparse
import fcntl
import importlib
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / ".local/python")]
from persona_associations.device import isolate

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("archive","pilot","review","develop","evaluate","controls","temporal","analysis","atlas","check"))
    parser.add_argument("options", nargs="*")
    args = parser.parse_args()
    (root / ".local").mkdir(exist_ok=True)
    with (root / ".local/ada.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = isolate()
        modules = {"archive":"archive","pilot":"acquire","review":"acquire","develop":"acquire","evaluate":"acquire","controls":"acquire","temporal":"timecourse","analysis":"analysis","atlas":"exhibits","check":"check"}
        import torch
        with torch.inference_mode():
            importlib.import_module("phase2."+modules[args.stage]).run(args.stage, args.options, device)
