"""Run or summarize the explicitly exploratory order comparison on the isolated external Ada."""

import argparse
import fcntl
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / ".local/python")]
from persona_associations.device import isolate

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("qwen", "phi", "summarize"))
    action = parser.parse_args().action
    (root / ".local").mkdir(exist_ok=True)
    with (root / ".local/ada.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = isolate()
        assert device["bus"].lower() == "00000000:2f:00.0"
        import torch
        from phase3 import order_audit

        with torch.inference_mode():
            if action == "summarize":
                order_audit.summarize()
            else:
                order_audit.acquire(action, device)
