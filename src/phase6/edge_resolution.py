"""Descriptive edge-direction sensitivity to independently calibrated packing error."""

from .common import OUT, load_arrays, read, tensor, torch
from .graph import boundary, gains, load_cohort, source_prediction
from .statistics import estimate


def probability_difference(laws, n):
    cells = laws[..., :n].reshape(*laws.shape[:-3], 2, 2, n, n)
    return cells[..., 0, :, :] - cells[..., 1, :, :]


def replicate(model, family, n):
    original = load_arrays(OUT / "core" / model / (family + ".npz"))["p"]
    alternate = load_arrays(OUT / "precision" / model / (family + ".npz"))["alternate"]

    def explicit(law):
        return torch.stack((law[0, :, :n] - law[1, :, :n], law[2, :, :n] - law[3, :, :n]))

    before = probability_difference(original, n)
    after = probability_difference(alternate, n)
    assert torch.equal(before, explicit(original)) and torch.equal(after, explicit(alternate))
    return before, after


def examine(model, primary):
    ref = load_arrays(OUT / "calibration" / (model + ".npz"))
    fit = read(OUT / "calibration" / (model + ".json"))
    parts = ref["parts"]
    n = len(ref["a"])
    original, alternate = replicate(model, "N000", n)
    floor = (4 * (original - alternate).abs().amax(0)).clamp_min(1e-12)

    example, repeat = replicate(model, "N032", n)
    resolved = example.abs() > floor
    repeat_sign = example.sign() == repeat.sign()
    audit = dict(
        fraction_above_floor=float(resolved.double().mean()),
        agreement_all=float(repeat_sign.double().mean()),
        agreement_above_floor=float(repeat_sign[resolved].double().mean())
        if resolved.any()
        else None,
    )

    _, laws, natural = load_cohort(model, "evaluation")
    laws = laws[natural]
    source, target, _ = boundary(laws, parts)
    delta = probability_difference(laws, n).flip(1)
    mask = delta[:, :, parts[:, 1]].abs() > floor[parts[:, 1]]
    axes = (1, 2, 3, 4)
    count = mask.sum(axes)
    covered = count > 0
    divisor = count[covered].double()
    outcomes = {}
    for kind, key in fit["choices"].items():
        method, mode = key.split(".")
        sg, tg = gains(ref["a"], parts, mode)
        forecast = source_prediction(source, ref["W_" + method], sg, tg, method == "marginal")
        forecast *= fit["scales"][key]
        correct = forecast.sign() == target.sign()
        all_cell = correct.double().mean(axes)
        assert abs(float(all_cell.mean()) - primary["methods"][key]["direction"]["mean"]) < 1e-12
        outcomes[kind] = (correct & mask).sum(axes)[covered].double() / divisor
    return dict(
        eligible_families=len(laws),
        families_with_resolved_edges=int(covered.sum()),
        floor_quantiles=floor.quantile(tensor([0, 0.25, 0.5, 0.75, 1])).tolist(),
        evaluation_repack=audit,
        fraction_above_floor=estimate(mask.double().mean(axes)),
        strengthening_fraction=estimate(
            ((target > 0) & mask).sum(axes)[covered].double() / divisor
        ),
        direction_above_floor={k: estimate(v) for k, v in outcomes.items()},
        paired_direction_gain={
            k: estimate(outcomes["graph"] - outcomes[k]) for k in ("baseline", "null")
        },
        units="Per-cell absolute AB-minus-BA probability change. The empirical floor comes from two packings of one development family and measures sensitivity to that numerical choice.",
    )
