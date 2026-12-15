"""Run a Phase 8 experiment under the project-wide physical Ada lock."""
import fcntl
import importlib
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / ".local/python")]
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

if __name__ == "__main__":
    (root / ".local/phase8").mkdir(parents=True, exist_ok=True)
    with (root / ".local/ada.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        from persona_associations.device import isolate
        device = {k: v for k, v in isolate().items() if k != "free_at_launch_mib"}
        assert (device["device_id"], device["bus"].lower()) == ("02fceae24e39", "00000000:2f:00.0")
        import torch
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.inference_mode():
            importlib.import_module("phase8." + sys.argv[1]).run(sys.argv[2:], device)
