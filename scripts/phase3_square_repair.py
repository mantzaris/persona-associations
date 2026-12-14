"""Remeasure one invalid square-network cue, or verify the public repair without weights."""

import argparse
import fcntl
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / ".local/python")]
from persona_associations.device import isolate

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("acquire", "verify"))
    args = p.parse_args()
    (root / ".local").mkdir(exist_ok=True)
    with (root / ".local/ada.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = isolate()
        assert device["bus"].lower() == "00000000:2f:00.0"
        import torch
        from phase3 import square_repair

        with torch.inference_mode():
            if args.action == "acquire":
                square_repair.acquire(device)
            square_repair.verify()
