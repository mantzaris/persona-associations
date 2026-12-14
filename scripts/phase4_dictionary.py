"""Repeat the secondary adaptive and exhaustive audit under a single shared conditional probability tree."""

import fcntl, os, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / ".local/python")]
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
if __name__ == "__main__":
    model = sys.argv[1]
    assert model in ("nemo", "qwen", "phi")
    with (root / ".local/ada.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        from persona_associations.device import isolate

        device = isolate()
        assert device["bus"].lower() == "00000000:2f:00.0"
        import torch

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        from phase4.dictionary_recheck import recheck

        with torch.inference_mode():
            recheck(model, device)
