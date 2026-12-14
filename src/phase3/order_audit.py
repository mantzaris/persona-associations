"""Post hoc unsigned order contrasts and an independent same-checkpoint FP32 case check."""

from .common import OUT, ROOT, boot, checkpoint, load_arrays, put, read, torch
from .theory import tv_bounds

CONTENTS = ("ordinary", "perspective")
BLOCK = ("permutation0", "permutation1")
CUES = ["chef", "key"]
WORDS = ["kitchen", "cook", "lock", "keys"]


def acquire(model, device):
    import gc
    import hashlib
    import json
    import time
    from transformers import AutoModelForCausalLM
    from persona_associations.device import gpu_tree
    from phase2.reader import MODELS
    from .assay import check_lock
    from .generation import Subject
    from .material import messages, PROMPTS
    from .precision import direct
    from .time import build_history

    check_lock()
    folder = OUT / "order_precision"
    folder.mkdir(exist_ok=True)
    table = folder / (model + ".npz")
    meta = folder / (model + ".json")
    if table.exists() and meta.exists():
        return
    start = time.monotonic()
    reader = Subject(model)
    reader.set_surfaces(read(OUT / "vocabulary.json"))
    q, answer = read(OUT / "anchor_selection.json")["anchors"][0]
    del reader.core, reader.net
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reader.net = AutoModelForCausalLM.from_pretrained(
        ROOT / ".local/models" / MODELS[model][0],
        local_files_only=True,
        dtype=torch.float32,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    ).eval()
    reader.core = reader.net.model
    gpu_tree([*reader.net.parameters(), *reader.net.buffers()])
    assert next(reader.net.parameters()).dtype == torch.float32
    arrays = {}
    hashes = {}
    for kind in CONTENTS:
        data = read(OUT / "time" / f"{model}_{kind}_06" / "trials.json")
        phrases = {int(k): v for k, v in data["phrases"].items()}
        by_name = {(row["schedule"], row["t"]): row for row in data["trials"]}
        for label in BLOCK:
            row = by_name[label, 16]
            turns = build_history(row["seq"], phrases)
            digest = hashlib.sha256(json.dumps(turns, ensure_ascii=False).encode()).hexdigest()[:18]
            assert digest == row["key"] and data["anchors"][row["row"]]["matched"]
            rows = [reader.prompt(turns + messages([(q, answer)]), PROMPTS[0].format(c)) for c in CUES]
            key = kind + "_" + label
            hashes[key] = digest
            arrays[key] = direct(reader, rows, WORDS, batch=4)
            if key == "ordinary_permutation0":
                arrays["identical_repeat"] = direct(reader, rows, WORDS, batch=4)
            print(model, key, "direct FP32", flush=True)
    checkpoint(table, **arrays)
    put(
        meta,
        dict(
            status="exploratory_follow_up",
            model=model,
            family=6,
            cues=CUES,
            words=WORDS,
            schedules=list(BLOCK),
            content=list(CONTENTS),
            checkpoint_turn=16,
            history_hashes=hashes,
            precision="float32, TF32 disabled, native teacher forcing",
            batch=4,
            seconds=time.monotonic() - start,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            device={k: device[k] for k in ("device", "device_id", "bus")},
        ),
    )


def summarize():
    out = {}
    for model in ("qwen", "phi", "nemo"):
        families = range(6, 10 if model == "nemo" else 14)
        precision = load_arrays(OUT / "order_precision" / (model + ".npz")) if model != "nemo" else None
        allrows = []
        by_kind = {}
        common_reset = None
        reset_max = 0.0
        for kind in CONTENTS:
            rows = []
            for family in families:
                folder = OUT / "time" / f"{model}_{kind}_{family:02}"
                meta = read(folder / "trials.json")
                p = load_arrays(folder / "readouts.npz")["logp"].double().exp()
                index = {(t["schedule"], t["t"]): t["row"] for t in meta["trials"]}
                reset = p[index["reset", 0]]
                if common_reset is None:
                    common_reset = reset
                reset_max = max(reset_max, float((reset - common_reset).abs().max()))
                record = dict(family=family, kind=kind)
                for label, pair in (
                    ("blocked", BLOCK),
                    ("alternating", ("permutation2", "permutation3")),
                    ("washout", ("wash_plus", "wash_minus")),
                ):
                    a, b = [p[index[name, 16]] for name in pair]
                    lo, _ = tv_bounds(a, b)
                    record[label] = float(lo.mean())
                rows.append(record)
                if family == 6 and precision is not None:
                    cue_ids = [meta["cues"].index(c) for c in CUES]
                    word_ids = [meta["targets"].index(w) for w in WORDS]
                    bf = [p[index[name, 16]][cue_ids][:, word_ids] for name in BLOCK]
                    fp = [precision[kind + "_" + name].double().exp() for name in BLOCK]
                    du, dv = bf[0] - bf[1], fp[0] - fp[1]
                    by_kind.setdefault(kind, {})["direct_precision_case"] = dict(
                        bf16_tv_lower=float(tv_bounds(*bf)[0].mean()),
                        fp32_tv_lower=float(tv_bounds(*fp)[0].mean()),
                        signed_delta_rms_error=float((du - dv).square().mean().sqrt()),
                        fp32_delta_rms=float(dv.square().mean().sqrt()),
                        cells=du.numel(),
                    )
            by_kind.setdefault(kind, {}).update(
                {k: boot([r[k] for r in rows]) for k in ("blocked", "alternating", "washout")}
            )
            allrows.extend(rows)
        repeat = (
            None
            if precision is None
            else float((precision["identical_repeat"] - precision["ordinary_permutation0"]).abs().max())
        )
        out[model] = dict(
            contents=by_kind,
            family_rows=allrows,
            reset_probability_max_difference=reset_max,
            identical_fp32_repeat_log_max=repeat,
        )
    put(OUT / "order_effects.json", out)
