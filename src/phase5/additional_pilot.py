"""Compatibility and full-residency pilot for the other local 8B checkpoint."""

import subprocess
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
from persona_associations.device import gpu_tree
from phase3.material import messages
from .design import exchanges
from .common import *


def run(args, device):
    path = ROOT / ".local/models/qwen-review"
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    f = read(DATA / "families.json")[0]
    hist = messages(exchanges(f, 0, "AB", 8, "standard"))
    q, a = ORIGINAL["anchors"][0]
    full = [
        dict(role="system", content="You are a helpful assistant."),
        *hist,
        dict(role="user", content=q),
    ]
    opts = dict(tokenize=True, enable_thinking=False)
    prompt = tok.apply_chat_template(full, add_generation_prompt=True, **opts)
    provided = tok.apply_chat_template(
        full + [dict(role="assistant", content=a)], add_generation_prompt=False, **opts
    )
    record = dict(
        model="Qwen3-8B",
        revision=path.resolve().name,
        development=f["id"],
        generator_matches_supplied_prefix=provided[: len(prompt)] == prompt,
        prompt_suffix=tok.decode(prompt[-14:]),
        provided_suffix=tok.decode(provided[-14:]),
        device=device,
    )

    def free_memory():
        return int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    device["bus"],
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            ).strip()
        )

    if args == ["idle"]:
        for _ in range(30):
            if free_memory() > 31000:
                break
            time.sleep(1)
        assert free_memory() > 31000
    record["free_before_load_mib"] = free_memory()
    try:
        net = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.float32,
            device_map={"": "cuda:0"},
            local_files_only=True,
            attn_implementation="sdpa",
        ).eval()
        gpu_tree([*net.parameters(), *net.buffers()])
        logits = net(input_ids=tensor([prompt], torch.long), logits_to_keep=1, use_cache=True).logits
        record.update(
            fp32_forward=True,
            next_token=tok.decode([int(logits[0, -1].argmax())]),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
    except torch.OutOfMemoryError as exc:
        record.update(
            fp32_forward=False,
            allocation_message=str(exc),
            failure="CUDA allocation during full-residency load or native forward",
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
    put(
        OUT / "calibration" / ("additional_idle_pilot.json" if args else "additional_pilot.json"), record
    )
