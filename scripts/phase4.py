"""Run one Phase 4 stage with isolated Ada hardware and a repository-local lock."""

import argparse
import fcntl
import importlib
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / ".local/python")]
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=(
            "author",
            "materials",
            "panel",
            "acquire",
            "calibrate",
            "freeze",
            "open",
            "analysis",
            "wide",
            "mechanism",
            "theory",
            "atlas",
            "audit",
            "auxiliary",
            "features",
            "gephi",
            "report",
        ),
    )
    parser.add_argument("args", nargs="*")
    opt = parser.parse_args()
    (root / ".local/phase4").mkdir(parents=True, exist_ok=True)
    with (root / ".local/ada.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        from persona_associations.device import isolate

        device = isolate()
        assert device["bus"].lower() == "00000000:2f:00.0"
        import torch

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        if opt.stage in ("analysis", "calibrate", "atlas", "audit", "theory", "report"):
            torch.use_deterministic_algorithms(True)
        module = {
            "author": "material",
            "materials": "material",
            "acquire": "acquisition",
            "calibrate": "study",
            "freeze": "registration",
            "open": "registration",
            "analysis": "study",
            "wide": "secondary",
            "mechanism": "mechanism",
            "auxiliary": "secondary",
        }.get(opt.stage, opt.stage)
        with torch.inference_mode():
            getattr(importlib.import_module("phase4." + module), opt.stage)(opt.args, device)
