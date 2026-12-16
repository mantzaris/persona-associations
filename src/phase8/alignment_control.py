"""Hold the fitted cross-model rank fixed when breaking training-family correspondence."""
from .alignment import archive_pair, paired_maps
from .common import MODELS, OUT, arange, tensor, torch, put


def run(args, device):
    phase, = args
    assert phase in ("historical", "fresh")
    training_families, train = archive_pair(6)
    held_families, held = archive_pair(7 if phase == "historical" else "fresh")
    count = len(training_families)
    schedule = tensor([f["index"] % 16 for f in training_families], torch.long)
    wrong = arange(count)
    for level in schedule.unique():
        ids = arange(count)[schedule == level]
        assert len(ids) > 1
        wrong[ids] = ids.roll(1)
    assert (wrong != arange(count)).all() and torch.equal(schedule[wrong], schedule)
    models = {}
    for j, src in enumerate(MODELS):
        dst = MODELS[1-j]
        results = {}
        for label, target in (("paired", train[1-j]), ("wrong_family", train[1-j][wrong])):
            row, = paired_maps(train[j], target, held[j], held[1-j], count, 8, False,
                               training_families, held_families, True, j, src, dst)
            results[label] = row
        models[src] = results
    put(OUT / ("alignment_control_"+phase+".json"), dict(device=device, models=models,
        held_families=len(held_families),
        scope="Post-unblinding explanatory check. Both fits use the same 32-axis per-checkpoint training subspaces, "
        "ridge penalty, rank-eight cap, inputs, training families and scoring. The wrong-family fit cycles every "
        "target within its original historical schedule. No family remains matched, and test targets are identical."))
