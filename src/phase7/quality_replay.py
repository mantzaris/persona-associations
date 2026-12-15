"""Recompute aggregate judge calibration without loading a checkpoint or rerating a stimulus."""

from persona_associations.io import read_rows
from .common import *


def run(args, device):
    for m in MODELS:
        rows = read_rows(OUT / "tables" / ("review_" + m + ".csv"))
        rates = {}
        for kind in ("relation", "fidelity"):
            use = [r for r in rows if r["key"].startswith("control/" + kind)]
            truth = tensor([int(r["key"].split("/")[-1]) for r in use], torch.bool)
            yes = tensor([int(r["yes"]) for r in use], torch.bool)
            se = float(yes[truth].double().mean())
            sp = float((~yes[~truth]).double().mean())
            rates[kind] = dict(
                sensitivity=se, specificity=sp, qualified=min(se, sp) >= 0.75
            )
        put(
            OUT / "quality" / (m + ".json"),
            dict(
                rates=rates,
                items=len(rows),
                device=device,
                role="Outcome-blind descriptive screen; factual eligibility alone defines the primary sample.",
            ),
        )
