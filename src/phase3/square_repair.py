"""Forensic recovery of the original four matrices and coherent scoring of their bee row."""

import hashlib
import io
import numpy as np
from .common import OUT, ROOT, checkpoint, load_arrays, put, read, torch

CUE = "bee"
ORIGINAL = {
    "qwen_-1_0": "5d335d25bcd10b2ea1215f55c48f8482fbc141b7fdc711cf0fb4b71bb9be2fe3",
    "qwen_-1_1": "22a437421409d202658951eda582853c48ac46e6a8fd8fe692d6954da48de9fa",
    "qwen_1_0": "20624d9ac7fc5b96512cdd60f8d517a5cfc674ac04d0fdc5912b73bf098a6a27",
    "qwen_1_1": "6e03bcee0e6adecfbb2498ac9d1c5301b7ef997d7ccafa1f84142e0a4f81cf90",
}
FOLDER = OUT / "square_repair"


def score(reader, row, words):
    # All paths for all 320 words share one native probability law at each parent.
    tokens, depth, branch, parents, targets, variant, owner, n = reader.trie(words)
    ids, valid = reader._batch([row])
    s = ids.shape[1]
    t = len(tokens)
    inputs = torch.cat((ids, tokens[None, :]), 1)
    positions = torch.cat((valid.cumsum(1) - 1, valid.sum(1, keepdim=True) - 1 + depth), 1)
    visible = torch.zeros(s + t, s + t, device=ids.device, dtype=torch.bool)
    visible[:, :s] = True
    visible[:s, :s] = torch.ones(s, s, device=ids.device, dtype=torch.bool).tril()
    visible[s:, s:] = branch
    dtype = next(reader.net.parameters()).dtype
    mask = torch.zeros(1, 1, s + t, s + t, device=ids.device, dtype=dtype).masked_fill_(
        ~visible, torch.finfo(dtype).min
    )
    h = reader.core(
        input_ids=inputs, attention_mask=mask, position_ids=positions, use_cache=False
    ).last_hidden_state[0, s - 1 :]
    lp = torch.empty(len(parents), device=ids.device, dtype=torch.double)
    for start in range(0, len(h), 24):
        end = min(start + 24, len(h))
        use = (parents >= start) & (parents < end)
        # The numerator and its normalizer come from identical logits. Use double for normalization.
        law = reader.net.lm_head(h[start:end]).double().log_softmax(-1)
        lp[use] = law[parents[use] - start, targets[use]]
    path_scores = torch.zeros(len(owner), device=ids.device, dtype=torch.double)
    path_scores.scatter_add_(0, variant, lp)
    values = torch.stack([path_scores[owner == j].logsumexp(0) for j in range(n)])
    assert values.isfinite().all() and float(values.exp().sum()) <= 1 + 1e-12
    return values


def archive_hash(x):
    stream = io.BytesIO()
    np.savez_compressed(stream, logp=x.detach().cpu().numpy())
    return hashlib.sha256(stream.getvalue()).hexdigest()


def acquire(device):
    import gc
    import time
    from phase2.reader import MODELS
    from transformers import AutoModelForCausalLM
    from persona_associations.device import gpu_tree
    from .assay import check_lock
    from .design import condition
    from .generation import Subject
    from .material import messages, PROMPTS

    check_lock()
    FOLDER.mkdir(exist_ok=True)
    bundle = FOLDER / "qwen_bee.npz"
    metadata = FOLDER / "qwen_bee.json"
    if not (bundle.exists() and metadata.exists()):
        start = time.monotonic()
        v = read(OUT / "vocabulary.json")
        words = v["nested"][:320]
        index = words.index(CUE)
        reader = Subject("qwen")
        reader.set_surfaces(v)
        qa = read(OUT / "anchor_selection.json")["anchors"][0]
        rows = {}
        raw = {}
        for sign in (-1, 1):
            for r in (0, 1):
                key = f"qwen_{sign}_{r}"
                path = OUT / "large" / (key + ".npz")
                assert hashlib.sha256(path.read_bytes()).hexdigest() == ORIGINAL[key]
                assert read(path.with_suffix(".json"))["targets"] == words
                raw[key] = load_arrays(path)["logp"][index].clone()
                rows[key] = reader.prompt(
                    condition(12, 0, sign, r) + messages([qa]), PROMPTS[0].format(CUE)
                )
        arrays = {"original_" + k: x for k, x in raw.items()}
        for dtype in ("bf16", "fp32"):
            if dtype == "fp32":
                del reader.core, reader.net
                gc.collect()
                torch.cuda.empty_cache()
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
                reader.net = AutoModelForCausalLM.from_pretrained(
                    ROOT / ".local/models" / MODELS["qwen"][0],
                    local_files_only=True,
                    dtype=torch.float32,
                    device_map={"": "cuda:0"},
                    attn_implementation="sdpa",
                ).eval()
                reader.core = reader.net.model
                gpu_tree([*reader.net.parameters(), *reader.net.buffers()])
            for k, row in rows.items():
                arrays[dtype + "_" + k] = score(reader, row, words)
                print(dtype, k, round(float(arrays[dtype + "_" + k].exp().sum()), 8), flush=True)
        checkpoint(bundle, **arrays)
        put(
            metadata,
            dict(
                affected_cue=CUE,
                row_index=index,
                affected_subject="qwen",
                family="P12",
                dimension="horizon",
                original_revision="0d60ec468b0e12cfafdba804b223a62c20cfd1d4",
                original_sha256=ORIGINAL,
                rule="Replace the same cue across both polarities and both rewrites by a one-tree BF16 forward; normalize each parent in float64 from one logit vector. Independently validate the row in FP32 with TF32 disabled.",
                rows={
                    k: {
                        tag: float(arrays[tag + "_" + k].double().exp().sum())
                        for tag in ("original", "bf16", "fp32")
                    }
                    for k in rows
                },
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                seconds=time.monotonic() - start,
                device={k: device[k] for k in ("device", "device_id", "bus")},
            ),
        )
    data = load_arrays(bundle)
    index = read(metadata)["row_index"]
    for key, sha in ORIGINAL.items():
        path = OUT / "large" / (key + ".npz")
        matrix = load_arrays(path)["logp"]
        matrix[index] = data["original_" + key]
        assert archive_hash(matrix) == sha
        matrix[index] = data["bf16_" + key].to(matrix.dtype)
        checkpoint(path, logp=matrix)


def verify():
    data = load_arrays(FOLDER / "qwen_bee.npz")
    meta = read(FOLDER / "qwen_bee.json")
    index = meta["row_index"]
    assert meta["original_sha256"] == ORIGINAL
    for k, sha in ORIGINAL.items():
        row = load_arrays(OUT / "large" / (k + ".npz"))["logp"]
        assert torch.equal(row[index], data["bf16_" + k].to(row.dtype))
        assert float(row.double().exp().sum(1).max()) <= 1 + 1e-8
        for tag in ("bf16", "fp32"):
            assert float(data[tag + "_" + k].double().exp().sum()) <= 1 + 1e-12
        row[index] = data["original_" + k]
        assert archive_hash(row) == sha
    print(
        "Recovered all four original matrix digests and verified all corrected row masses.", flush=True
    )
