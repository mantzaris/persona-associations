"""Check independently refitted development models before restoring registered inputs."""
from pathlib import Path

from .common import CACHE, MODELS, file_hash, load_arrays, put, read, tensor, torch


SCORE_LIMIT = 1e-9
OPERATOR_LIMIT = 1e-9


def max_difference(first, second):
    assert first.shape == second.shape and first.dtype == second.dtype
    return float((first - second).abs().max())


def global_statistics(summary):
    """Remove and collect only continuous global-observer scores; all other fields must match."""
    values = []
    for model in MODELS:
        row = summary["models"][model]
        selection = row["selection"]
        values.append(selection["global_model"].pop("mean"))
        for candidate in selection["grid"]:
            if candidate.get("name") in ("temperature", "marginals"):
                values.append(candidate.pop("mean"))
        for direction in ("forward", "reverse"):
            scores = row[direction]["scores"]["global_model"]
            values.extend(scores.pop(key) for key in ("mean", "lo", "hi"))
    return tensor(values)


def audit_model(reference, refit, model):
    archive = Path("operators") / (model + ".npz")
    old, new = [load_arrays(d / archive) for d in (reference, refit)]
    assert old.keys() == new.keys()
    for key in old.keys() - {"global_basis", "global_coef"}:
        assert torch.equal(old[key], new[key]), (model, key)
    basis, fit_basis = old["global_basis"], new["global_basis"]
    assert basis.shape == fit_basis.shape
    projector_error = max_difference(basis.T @ basis, fit_basis.T @ fit_basis)
    operator = basis.T @ old["global_coef"]
    fit_operator = fit_basis.T @ new["global_coef"]
    operator_error = max_difference(operator, fit_operator)
    scale = max(1.0, float(operator.abs().max()))
    assert projector_error <= OPERATOR_LIMIT and operator_error <= OPERATOR_LIMIT * scale
    historical = Path("historical") / (model + ".npz")
    old, new = [load_arrays(d / historical) for d in (reference, refit)]
    assert old.keys() == new.keys()
    score_errors = {}
    for key in old:
        if key in ("global_model", "single_global"):
            score_errors[key] = max_difference(old[key], new[key])
            assert score_errors[key] <= SCORE_LIMIT
        else:
            assert torch.equal(old[key], new[key]), (model, key)
    return dict(
        operator_max_absolute_error=operator_error, operator_scale=scale,
        basis_projector_max_absolute_error=projector_error,
        historical_family_score_max_absolute_errors=score_errors,
        all_other_operator_and_historical_arrays_equal=True,
    )


def run(args, device):
    reference, refit = (Path(path) for path in args)
    original, replay = [read(d / "development.json") for d in (reference, refit)]
    difference = max_difference(global_statistics(original), global_statistics(replay))
    assert original == replay, "A model choice or a non-global development statistic changed"
    assert difference <= SCORE_LIMIT
    models = {model: audit_model(reference, refit, model) for model in MODELS}
    files = ["development.json"] + [
        f"{directory}/{model}.npz" for directory in ("operators", "historical") for model in MODELS
    ]
    pairs = {name: dict(registered=file_hash(reference / name), refitted=file_hash(refit / name))
             for name in files}
    receipt = dict(device=device, models=models, training_global_score_max_absolute_error=difference,
                   score_limit=SCORE_LIMIT, operator_limit_scaled_by_max_entry=OPERATOR_LIMIT,
                   exact_selection_and_non_global_training_statistics=True, hashes=pairs)
    put(CACHE / "refit_verification.json", receipt)
    print("Independently refitted historical operands:", models, flush=True)
