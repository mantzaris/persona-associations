"""Freeze development choices, optional gates and estimator binaries before held-out acquisition."""

import subprocess
from datetime import datetime, timezone
from .common import *
from .design import signature, DIMS
from .inference import block, model_fits
from . import geometry, memory


def run(opts, device):
    if list(OUT.glob("assay/*/P1[2-9]*.json")) or list(OUT.glob("assay/*/P2*.json")):
        raise RuntimeError("Cannot refit after held-out acquisition")
    if (
        any((OUT / k).exists() for k in ("large", "frequencies", "heldout_open.json"))
        or list(OUT.glob("time/*_0[6-9]/trials.json"))
        or list(OUT.glob("time/*_1[0-3]/trials.json"))
        or list(OUT.glob("rationale/*/P1[2-9]*.json"))
    ):
        raise RuntimeError("Held-out auxiliary observations already exist")
    if (OUT / "freeze_receipt.json").exists():
        raise RuntimeError("Protocol already locked")
    import hashlib
    from .design import condition

    coding = []
    for coder in ("qwen", "phi"):
        for subject in ("qwen", "phi", "nemo"):
            for cohort, half in (("develop", 48), ("validate", 24)):
                p = OUT / "advice" / f"{coder}_{subject}_{cohort}.csv"
                rows = read_rows(p)
                expected = half if subject == "nemo" else 2 * half
                assert len(rows) == len({r["id"] for r in rows}) == expected, p
                coding.append(p)
    history = read(OUT / "history_only.json")
    assert len(history["ids"]) == 384
    for tag, digest in zip(history["ids"], history["text_sha256"], strict=True):
        f, d, s, r, *kind = tag.split("_")
        h = condition(int(f[1:]), int(d), int(s), int(r), kind[0] if kind else "ordinary")
        assert hashlib.sha256(" ".join(x["content"] for x in h).encode()).hexdigest() == digest, tag
    put(OUT / "family_registry.json", signature())
    from .secondary import lexical
    from .frontier import summarize
    from .dictionary_mass import summarize as summarize_mass

    put(OUT / "development_transfer.json", lexical())
    summarize()
    summarize_mass()
    result = {
        "models": {},
        "memory": {},
        "cutoffs": dict(
            practical_accuracy=0.65,
            recognition=0.70,
            min_check_delta=0.1,
            behavior_r=0.35,
            validity=0.90,
            flip=0.15,
            behavior_relative_gain=0.05,
            temporal_endpoint=0.75,
            reconstruction_rank=4,
        ),
    }
    for model in ("qwen", "phi", "nemo"):
        ids = list(range(4 if model == "nemo" else 8))
        val = list(range(8, 10 if model == "nemo" else 12))
        dev = block(model, ids)
        v = block(model, val)
        w, info = model_fits(dev, v, model)
        w.update(geometry.fit(dev))
        if model != "nemo":
            from . import rationale

            rw, ri = rationale.fit(model)
            w.update(rw)
            result.setdefault("rationale", {})[model] = ri
            from . import state_space

            for kind in ("ordinary", "perspective"):
                dy = state_space.fit(model, kind)
                w.update({f"dyn_{kind}_{k}": value for k, value in dy.items()})
                result.setdefault("bivariate_validation", {})[model + "_" + kind] = state_space.evaluate(
                    model, kind, range(4, 6), dy
                )[0]
        checkpoint(OUT / "fits" / (model + ".npz"), **w)
        for d, dim in enumerate(DIMS):
            x = (dev["net"][:, d, :, 1] - dev["net"][:, d, :, 0]) @ w[f"{d}_direction"]
            sig = x.mean(1).std()
            info[dim]["development_precision"] = dict(
                dev_sd=float(sig),
                planned_families=8 if model == "nemo" else 16,
                projected_halfwidth=float(1.96 * sig / (8 if model == "nemo" else 16) ** 0.5),
                detectable_80pct=float(2.8 * sig / (8 if model == "nemo" else 16) ** 0.5),
            )
        result["models"][model] = info
        if model != "nemo":
            for kind in ("ordinary", "perspective"):
                models = memory.fit(model, kind, range(4))
                validation, _, _ = memory.evaluate(model, kind, range(4, 6), models)
                result["memory"][model + "_" + kind] = dict(fits=models, validation=validation)
    put(OUT / "frozen_models.json", result)
    v = read(OUT / "vocabulary.json")
    anchors = read(OUT / "anchor_selection.json")
    protocol = ROOT / "plan/Phase_3_Protocol.md"
    initial = protocol.read_text().split("\n## Frozen calibration record")[0].rstrip()
    protocol.write_text(initial + "\n")
    with protocol.open("a") as f:
        f.write("\n## Frozen calibration record\n\n")
        f.write(
            f"The development lexicon contains {len(v['union'])} normalized events across the two primary models. The common repeated panel has {len(v['targets'])} targets for {len(v['core'])} prespecified cues. The two factual anchors are “{anchors['anchors'][0][0]}” ({anchors['anchors'][0][1]}) and “{anchors['anchors'][1][0]}” ({anchors['anchors'][1][1]}).\n\n"
        )
        f.write(
            "| Model | Perspective | Manipulation accuracy, development / validation | Choice reliability, development / validation | Confirmatory behavior gate | Projected CI half-width |\n|---|---|---:|---:|---|---:|\n"
        )
        for m, t in result["models"].items():
            for dim, z in t.items():
                a, b = z["development"], z["validation"]
                f.write(
                    f"| {m} | {dim} | {a['recognition']:.3f} / {b['recognition']:.3f} | {a['r']:.3f} / {b['r']:.3f} | {a['behavior_pass'] and b['behavior_pass']} | {z['development_precision']['projected_halfwidth']:.5f} |\n"
                )
        f.write(
            "\nThe projections use development variation and the nominal topic count. Exact-answer loss can widen the intervals. Full fitted coefficients, lag shapes, thresholds, calibration and baseline choices are in frozen_models.json and fits/.\n"
        )
    sources = [
        ROOT / "plan/Phase_3_Protocol.md",
        ROOT / "configs/phase3.json",
        OUT / "vocabulary.json",
        OUT / "expansion_cues.json",
        OUT / "family_registry.json",
        OUT / "frozen_models.json",
        OUT / "anchor_selection.json",
        OUT / "history_only.npz",
        OUT / "history_only.json",
        ROOT / "scripts/phase3.py",
        *sorted((OUT / "fits").glob("*.npz")),
    ]
    sources.extend(
        ROOT / "src/phase3" / (name + ".py")
        for name in "common material design discover generation panels review calibrate assay time precision controls inference geometry theory memory freeze analyze secondary verify rationale state_space frontier dictionary_mass".split()
    )
    sources.extend((OUT / "input_balance.csv", OUT / "development_transfer.json"))
    sources.extend(OUT / f"events_{m}.json" for m in ("qwen", "phi", "nemo"))
    sources.extend(sorted(OUT.glob("distance_*.csv")))
    sources.extend(coding)
    sources.extend((OUT / "frontier_summary.json", OUT / "dictionary_mass_summary.json"))
    sources.extend(sorted((OUT / "dictionary_mass").glob("*/additional_events.json")))
    sources.extend(OUT / f"precision_{m}.json" for m in ("qwen", "phi"))
    put(
        OUT / "freeze_receipt.json",
        dict(
            recorded_utc=datetime.now(timezone.utc).isoformat(),
            heldout_observations=0,
            parent_revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            device=device,
            files={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
        ),
    )
