"""Development-only arithmetic sensitivity after the independent BF16 kernel replay."""
import fcntl
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / ".local/python")]
from persona_associations.device import isolate


def run(model):
    import torch
    from phase2.common import OUT, json_at, atomic_json
    from phase2.blocks import checkpoint
    from phase2.reader import Model
    from phase2.check import standard
    from phase2.acquire import complete
    from phase2.materials import ANCHORS
    from persona_associations.graphs import residual, offdiag
    from persona_associations.device import gpu_tree

    target = OUT / f"precision_{model}.npz"
    meta = OUT / f"precision_{model}.json"
    if target.exists() and meta.exists():
        return
    reader = Model(model)
    if model == "qwen":
        # End the BF16 residency before loading FP32 to avoid a transient duplicate output head.
        import gc
        from transformers import AutoModelForCausalLM
        from phase2.reader import MODELS
        del reader.core, reader.net
        gc.collect()
        torch.cuda.empty_cache()
        reader.net = AutoModelForCausalLM.from_pretrained(
            root/".local/models"/MODELS[model][0], local_files_only=True, dtype=torch.float32,
            device_map={"":"cuda:0"}, attn_implementation="sdpa").eval()
    else:
        reader.net.float()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if any(p.dtype != torch.float32 for p in reader.net.parameters()):
        raise RuntimeError("Incomplete precision conversion")
    gpu_tree([*reader.net.parameters(), *reader.net.buffers()])
    family = next(f for f in json_at(OUT/"materials.json") if f["id"] == "D00")
    anchor = json_at(OUT/"freeze.json")["anchors"][0]
    words = json_at(OUT/"panel.json")[:8]
    raw = []
    start = time.monotonic()
    for key in ("base1","relation1","order1","base2","relation2","order2"):
        h = complete(family["versions"][key], *ANCHORS[anchor])
        raw.append(standard(reader, h, words))
    scores = torch.stack(raw)
    r = residual(scores).reshape(2,3,8,8)
    d = r[:,1:]-r[:,:1]
    products = (d[0]*d[1])[:,offdiag(8)].mean(1)
    comparison = next(r for r in json_at(OUT/f"numerical_{model}.json")["estimands"]
                      if r["family"] == "D00" and r["backend"] == "direct")
    checkpoint(target, logp=scores)
    evidence = dict(model=model, family="D00", anchor=anchor, concepts=8, histories=6,
                    stored_weight_precision="BF16 checkpoint evaluated with FP32 weights on the Ada",
                    arithmetic="FP32 ordinary teacher forcing; TF32 disabled; batch 32",
                    relation=float(products[0]), order=float(products[1]), D=float(products[0]-products[1]),
                    direct_BF16_D=comparison["D"], peak_mib=torch.cuda.max_memory_allocated()/2**20,
                    seconds=time.monotonic()-start)
    atomic_json(meta,evidence)
    print(evidence,flush=True)

if __name__ == "__main__":
    with (root/".local/ada.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        isolate()
        import torch
        with torch.inference_mode():
            run(sys.argv[1])
