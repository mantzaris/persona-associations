"""Development-only organic vocabulary acquisition and independent prompt validation."""

import hashlib
import time
from .common import *
from .material import *
from .generation import Subject, sample


def tag(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def run(opts, device):
    model, phase = opts[:2]
    if phase == "pilot":
        cues = SEEDS[:32]
        contexts = ("inventory",)
        prompts = (0,)
        temps = (0, 0.7, 1.0)
    elif phase == "seed":
        cues = SEEDS
        contexts = ("inventory", "postcard")
        prompts = (0, 1, 2)
        temps = (0, 0.7, 0.7, 1.0, 1.0)
    elif phase == "expand":
        cues = read(OUT / "expansion_cues.json")[model]
        contexts = ("inventory", "postcard")
        prompts = (0, 1, 2)
        temps = (0, 0.7, 1.0)
    elif phase == "validate":
        cues = SEEDS
        contexts = ("validation1", "validation2", "validation3")
        prompts = (3,)
        temps = (0, 0.7, 1.0)
    else:
        raise ValueError(phase)
    reader = Subject(model)
    started = time.monotonic()
    for context in contexts:
        h = messages(DISC_CONTEXTS[context])
        for prompt in prompts:
            for sample_no, temp in enumerate(temps):
                target = OUT / "discovery" / model / f"{phase}_{context}_{prompt}_{sample_no}.json"
                if target.exists():
                    continue
                records = []
                for start in range(0, len(cues), 32):
                    group = cues[start : start + 32]
                    rows = [reader.prompt(h, PROMPTS[prompt].format(w)) for w in group]
                    seed = tag(f"{SEED} {model} {phase} {context} {prompt} {sample_no} {start}")
                    vals = sample(reader, rows, temp, seed)
                    for w, v in zip(group, vals):
                        records.append(dict(cue=w, domain=DOMAIN.get(w, "expanded"), **v))
                put(
                    target,
                    dict(
                        context=context, prompt=prompt, temperature=temp, rep=sample_no, records=records
                    ),
                )
        print(model, phase, context, len(cues), round(time.monotonic() - started, 1), flush=True)
    put(
        OUT / "resources" / f"discovery_{model}_{phase}.json",
        dict(
            seconds=time.monotonic() - started,
            forward_tokens=reader.forward_tokens,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            device=device,
            stage=phase,
        ),
    )
