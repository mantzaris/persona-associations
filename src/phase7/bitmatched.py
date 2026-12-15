"""A conventional word-coordinate encoder with the same dynamic and shared bit counts as eight roles."""

from .common import MODELS, OUT, V6, contrast, load_arrays, old, put, read, rows_csv, summary, torch
from .compression import compare, cos, full_metrics, linear_metrics, kron, orth
from .inference import cohort
from .observer import direction
from phase6.graph import partitions


def fit(train_changes):
    # Both rewrites contribute. Fit a single categorical destination index for each cue.
    agreement = (train_changes[:, 0] * train_changes[:, 1]).mean(0)
    return agreement.argmax(dim=1)


def model(m, stage):
    _, p, eligible, panels = old(m)
    p = p[..., :64]
    train = panels["train"] & eligible
    test = panels["test"] & eligible
    choice = fit(contrast(p)[train])
    if stage == "fresh":
        fresh, ok = cohort(m, "core", read(OUT / "design.json")["assigned"])
        p = torch.cat((p, fresh))
        train = torch.cat((train, torch.zeros_like(ok)))
        test = torch.cat((torch.zeros_like(eligible), ok))

    x = p.sqrt().flatten(2)
    d = contrast(p)
    y = d.flip(1)
    ix = torch.arange(64, device=d.device)
    subset = d[..., ix, choice]
    decoded = torch.zeros_like(d)
    decoded[..., ix, choice] = subset
    numeric = (
        cos(decoded.flatten(2), y.flatten(2)).mean(1),
        (decoded - y).square().mean((1, 2, 3)),
        decoded.square().mean((1, 2, 3)),
    )
    support = partitions(64)
    cfg = load_arrays(V6 / "calibration" / (m + ".npz"))
    baseline = full_metrics(x, cfg, support)[0]
    pop = load_arrays(OUT / "population" / (m + ".npz"))
    u, v = pop["co_dc_8_u"], pop["co_dc_8_v"]
    block = linear_metrics(x, orth(kron(u, v)), support)[0]
    methods = {"word_coordinate": numeric, "co_dc_8": block}
    diagnostics = {}
    for name, score in methods.items():
        diagnostics[name] = compare(score, baseline, test, train, 0, 1e-9)
        diagnostics[name].update(shared_bits=384, dynamic_coordinates=64, dynamic_bytes=512, cue_probes=64)
    difference = direction(numeric[0][test], 1e-9) - direction(block[0][test], 1e-9)
    angles = numeric[0][test] - block[0][test]
    return dict(
        training_families=int(train.sum()), evaluated_families=int(test.sum()),
        selected_response_indices=choice.tolist(), self_associations=int((choice == ix).sum()),
        methods=diagnostics,
        coordinate_minus_coblock_accuracy=summary(difference, 2145),
        coordinate_minus_coblock_cosine=summary(angles, 2146),
    )


def run(args, device):
    stage = args[0] if args else "archive"
    assert stage in ("archive", "fresh")
    results = {m: model(m, stage) for m in MODELS}
    put(OUT / ("bitmatched_" + stage + ".json"), dict(
        device=device, cohort=stage, lane="same_cues",
        allocation="Eight-role hard co-block encodes two three-bit assignments per word. The word selector encodes one six-bit response index per cue. Both use 384 shared bits and 64 dynamic float64 values per history. Both consume all 64 cue probes. The optional train-only probabilistic slope costs one scalar in either method.",
        fit="The selector maximizes mean cross-wording square-root order cross-product for each cue on eligible historical training families. Its decoded prediction sets unselected measured coordinates to zero. The two projections are scored against the full independent target.",
        status="Exploratory fixed-budget comparator specified during acquisition and before evaluation scoring.",
        models=results,
    ))
    rows_csv("bitmatched_" + stage + ".csv", [
        dict(model=m, cohort=stage, method=key, **row)
        for m, result in results.items() for key, row in result["methods"].items()
    ])
