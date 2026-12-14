"""Independently check the two exploratory CUDA scatter reductions in a clean archive."""

from phase4.cohort import Family as EarlierFamily
from .cohort import Family
from .common import (
    CACHE, CORE, DATA, GPU, OUT, PREV, ROOT, corr, h2, load_arrays, matching,
    put, rdm, read, read_rows, tensor, torch, upper,
)


def membership(menu, communities):
    """Select named responses for each community in fixed response-coordinate order."""
    group = communities[menu]
    labels = torch.arange(len(CORE), device=GPU)
    return group.unsqueeze(1) == labels[None, :, None]


def check_table(path, field, tolerance, independent):
    original = read_rows(CACHE / "reconstruction_reference" / path)
    rebuilt = read_rows(OUT / path)
    assert original and len(original) == len(rebuilt)
    initial, repeated, canonical = [], [], []
    for old, new in zip(original, rebuilt):
        assert list(old) == list(new), (path, "header")
        initial.append(float(old.pop(field)))
        repeated.append(float(new.pop(field)))
        assert old == new, (path, old["model"], old["family"])
        canonical.append(independent(old["model"], old["family"]))
    values = torch.stack((tensor(initial), tensor(repeated), torch.stack(canonical)))
    assert torch.isfinite(values).all()
    assert (values.sign() == values[0].sign()).all(), (path, "sign")
    deltas = (values[[0, 0, 1]] - values[[1, 2, 2]]).abs().amax(1)
    assert (deltas <= tolerance).all(), (path, deltas.tolist())
    return dict(
        column=field,
        rows=len(original),
        changed_values=int((values[0] != values[1]).sum()),
        max_original_vs_rebuild=float(deltas[0]),
        max_original_vs_fixed_order=float(deltas[1]),
        max_rebuild_vs_fixed_order=float(deltas[2]),
        absolute_limit=tolerance,
        identical_signs=True,
        other_fields_identical=True,
    )


def run(args, device):
    old_families = {f["id"]: f for f in read(ROOT / "data/phase4/families.json")}
    current_families = {f["id"]: f for f in read(DATA / "families.json")}
    parameters = read(PREV / "calibration.json")["models"]
    earlier_masks = {
        m: membership(tensor(p["menu_indices"], torch.long), tensor(p["word_community"], torch.long))
        for m, p in parameters.items()
    }
    weights = load_arrays(OUT / "calibration/weights.npz")
    current_masks = {
        m: membership(weights[m + "_rect"], weights[m + "_communities"])
        for m in ("qwen", "phi")
    }

    def earlier(model, family):
        history = EarlierFamily(model, old_families[family])
        laws = torch.stack([history.get(arm, r) for r in (0, 1) for arm in ("AB", "BA")])
        grouped = (laws.unsqueeze(-2) * earlier_masks[model]).sum(-1)
        return matching(*grouped, h2)

    def current(model, family):
        laws = Family(model, current_families[family]).get()
        grouped = (laws.unsqueeze(-2) * current_masks[model]).sum(-1)
        return corr(*upper(rdm(grouped)))

    receipt = {
        "discovery/families.csv": check_table("discovery/families.csv", "community", 1e-16, earlier),
        "tables/families.csv": check_table("tables/families.csv", "geometry_community", 1e-13, current),
    }
    put(CACHE / "reconstruction_communities.json", receipt)
