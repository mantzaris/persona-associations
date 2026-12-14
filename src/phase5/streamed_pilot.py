"""Low-peak checkpoint loading from disk into final CUDA parameters, with a complete-assay pilot."""

import subprocess
import time
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from persona_associations.device import gpu_tree
from phase4.engine import Reader
from .acquire import instruments, measure
from .design import PRIMARY
from .common import *


class StreamedReader(Reader):
    def __init__(self):
        path = ROOT / ".local/models/qwen-review"
        pin = read(ROOT / "configs/reviewer_files.json")["Qwen/Qwen3-8B"]
        assert pin["revision"] in path.resolve().name
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.name = "qwen3"
        self.dtype = torch.float32
        cfg = AutoConfig.from_pretrained(path, local_files_only=True)
        with init_empty_weights(include_buffers=False), torch.device(GPU):
            self.net = AutoModelForCausalLM.from_config(
                cfg, dtype=torch.float32, attn_implementation="sdpa"
            ).eval()
        assert not cfg.tie_word_embeddings
        expected = set(dict(self.net.named_parameters()))
        loaded = set()
        torch.cuda.empty_cache()
        for shard in sorted(path.glob("*.safetensors")):
            assert file_hash(shard) == pin["sha256"][shard.name]
            with safe_open(shard, framework="pt", device="cpu") as stream:
                for name in stream.keys():
                    assert name in expected and name not in loaded
                    module, attr = name.rsplit(".", 1)
                    owner = self.net.get_submodule(module)
                    data = stream.get_slice(name)
                    shape = data.get_shape()
                    dest = torch.empty(shape, device=GPU, dtype=self.dtype)
                    # File-backed native BF16 input slices transfer directly to their final FP32 GPU location.
                    chunk = max(1, 2**19 // max(1, dest.numel() // shape[0]))
                    for j in range(0, shape[0], chunk):
                        dest[j : j + chunk].copy_(data[j : j + chunk])
                    setattr(owner, attr, torch.nn.Parameter(dest, requires_grad=False))
                    loaded.add(name)
        assert loaded == expected
        self.core = self.net.model
        self.layers = [9, 18, 27, 36]
        self.end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.stops = {self.end, self.tok.eos_token_id}
        self.cfg = {"choice_limit": 10}
        self.forward_tokens = self.generated_tokens = 0
        self.tries = {}
        self.layouts = {}
        prior = read(ROOT / "results/ada_associations_v3/vocabulary.json")
        self.surfaces = {
            k: prior["surfaces"].get(k, [])
            for k in set(prior["nested"] + ORIGINAL["extended"])
        }
        self.root_bins = torch.arange(cfg.vocab_size, device=GPU) % 32
        self.sketch = (
            torch.randn(
                cfg.hidden_size, 32, device=GPU, generator=rng(874), dtype=torch.float32
            )
            / cfg.hidden_size**0.5
        )
        gpu_tree([*self.net.parameters(), *self.net.buffers()])
        assert all(p.dtype == torch.float32 for p in self.net.parameters())

    def format(self, messages, gen=True):
        return self.tok.apply_chat_template(
            self.chat_items(messages),
            tokenize=True,
            add_generation_prompt=gen,
            enable_thinking=False,
        )

    def prompt(self, history, text):
        if len(history) < 2 or history[-2]["content"] not in {
            q for q, a in ORIGINAL["anchors"]
        }:
            return super().prompt(history, text)
        # Ordinary Qwen3 re-rendering drops the empty thinking wrapper once a later user arrives.
        # Append the native new-user suffix to the exact prior emitted factual turn.
        whole = self.tok.apply_chat_template(
            self.chat_items(history + [dict(role="user", content=text)]),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        suffix = whole[whole.rindex("<|im_start|>user\n") :]
        return self.format(history, False) + self.tok.encode(
            suffix, add_special_tokens=False
        )


def run(args, device):
    split = args[0]
    if split == "evaluation":
        from .registration import check

        check()
        assert read(OUT / "calibration/streamed_pilot.json")["complete_assay"]
    for _ in range(30):
        free = int(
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
        if free > 31000:
            break
        time.sleep(1)
    record = dict(
        device=device,
        free_before_load_mib=free,
        complete_assay=False,
        prior_template_failure="Ordinary native chat re-rendering removed the preceding empty thinking wrapper before the association prompt. The append-only pilot retains the exact emitted factual prefix.",
    )
    try:
        model = StreamedReader()
        record["resident_mib"] = torch.cuda.memory_allocated() / 2**20
        fs = [f for f in read(DATA / "families.json") if f["split"] == split][
            : 1 if split == "development" else 8
        ]
        cues, menus = instruments("core", split)
        for f in fs:
            i = f["index"]
            rows = []
            ps = []
            bs = []
            for r in (0, 1):
                for arm in PRIMARY:
                    meta, v = measure(
                        model,
                        f,
                        (r, arm, 8, i % 2, (i // 2) % 2, "standard"),
                        cues,
                        menus,
                    )
                    rows.append(meta)
                    ps.append(v["p"])
                    bs.append(v["bins"])
            for start in (0, 4):
                for key in (
                    "native_multiset",
                    "turn_multiset",
                    "suffix",
                    "q_offset",
                    "answer_offset",
                    "end_offset",
                    "probe_offsets",
                ):
                    assert all(
                        row[key] == rows[start][key] for row in rows[start : start + 4]
                    )
            if split == "development":
                from phase3.precision import direct
                from .design import context

                _, h, _, _, _, _ = context(model, f, 0, "AB", 8, i % 2, "standard")
                q = model.prompt(h, ORIGINAL["prompts"][(i // 2) % 2].format(cues[0]))
                reference = direct(model, [q], menus[0][:1], batch=1).exp()[0, 0]
                record["direct_error"] = float((reference - ps[0][0, 0]).abs())
                assert record["direct_error"] < 1e-4
            dest = OUT / "core/qwen3" / f["id"]
            checkpoint(
                dest.with_suffix(".npz"), p=torch.stack(ps), bins=torch.stack(bs)
            )
            put(
                dest.with_suffix(".json"),
                dict(
                    model="qwen3",
                    family=f["id"],
                    split=split,
                    cues=cues,
                    menus=menus,
                    rows=rows,
                    device=device,
                    precision="fp32",
                    tf32=False,
                ),
            )
        record.update(
            complete_assay=True, peak_mib=torch.cuda.max_memory_allocated() / 2**20
        )
    except torch.OutOfMemoryError as exc:
        record.update(
            allocation_message=str(exc),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        if split == "evaluation":
            raise
    if split == "development":
        put(OUT / "calibration/streamed_pilot.json", record)
