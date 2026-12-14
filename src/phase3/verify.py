"""Independently reconstruct raw paired margins and study completeness on the Ada."""

from collections import Counter
import hashlib
from .common import *
from .design import DIMS, topic_id


def run(opts, device):
    reported = read_rows(OUT / "family_estimates.csv")
    index = {(r["model"], r["family"], r["dimension"]): r for r in reported}
    results = {}
    for model in ("qwen", "phi", "nemo"):
        w = load_arrays(OUT / "fits" / (model + ".npz"))
        errors = []
        massmax = []
        n = 0
        for i in range(12, 20 if model == "nemo" else 28):
            for d, dim in enumerate(DIMS):
                valid = True
                parts = []
                for r in range(2):
                    pos = []
                    coords = []
                    for s in (-1, 1):
                        f = OUT / "assay" / model / f"{topic_id(i)}_{d}_{s}_{r}_0_ordinary"
                        meta = read(f.with_suffix(".json"))
                        a = meta["anchor"]
                        valid &= a["ids"] == a["canonical"] and bool(a["terminated"])
                        pos.append((a["question_offset"], a["answer_offset"]))
                        lp = load_arrays(f.with_suffix(".npz"))["logp"].double()
                        p = lp.exp()
                        mass = p.sum(1)
                        assert lp.isfinite().all() and mass.max() < 1.0001
                        massmax.append(float(mass.max()))
                        coords.append(torch.cat((p.sqrt(), (1 - mass).clamp_min(0).sqrt()[:, None]), 1))
                    valid &= pos[0] == pos[1]
                    parts.append(
                        float(
                            ((coords[1] - coords[0]) * w[f"{d}_direction"].reshape_as(coords[0])).sum()
                        )
                    )
                report = index[model, topic_id(i), dim]
                assert (report["natural"] == "True") == valid
                errors.extend(
                    (abs(parts[0] - float(report["rw0"])), abs(parts[1] - float(report["rw1"])))
                )
                n += 1
        assert max(errors) < 1e-10
        results[model] = dict(
            family_dimensions=n,
            raw_margins=len(errors),
            max_abs_difference=max(errors),
            max_captured_mass=max(massmax),
        )
    time = {}
    for path in sorted((OUT / "time").glob("*/trials.json")):
        v = read(path)
        trials = v["trials"]
        anchors = v["anchors"]
        offsets = {}
        phrases = {int(s): words for s, words in v["phrases"].items()}
        content = {}
        for row in trials:
            anchor = anchors[row["row"]]
            offsets.setdefault(row["t"], set()).add((anchor["question_offset"], anchor["answer_offset"]))
            seen = Counter()
            turns = []
            for sign in row["seq"]:
                if row["schedule"].startswith("ref"):
                    index = 2 if row["schedule"].startswith("ref1") else 3
                else:
                    index = seen[sign] % 2
                turns.append(phrases[sign][index])
                seen[sign] += 1
            h = [
                entry
                for response in turns
                for entry in (
                    {"role": "user", "content": "What is recorded?"},
                    {"role": "assistant", "content": response},
                )
            ]
            digest = hashlib.sha256(json.dumps(h, ensure_ascii=False).encode()).hexdigest()[:18]
            assert digest == row["key"] == v["rows"][row["row"]], (path, row)
            content[row["schedule"], row["t"]] = turns
        assert all(len(q) == 1 for q in offsets.values()), path
        perms = [r for r in trials if r["schedule"].startswith("permutation") and r["t"] == 16]
        assert len(perms) == 4 and all(
            r["seq"].count(-1) == 4 and r["seq"].count(1) == 4 and r["seq"][-8:] == [0] * 8
            for r in perms
        )
        turns = [content[r["schedule"], 16] for r in perms]
        assert all(
            Counter(sequence) == Counter(turns[0]) and sequence[-8:] == turns[0][-8:]
            for sequence in turns
        )
        assert len({tuple(sequence) for sequence in turns}) == 4
        time[path.parent.name] = dict(
            rows=len(v["rows"]),
            checkpoints=len(trials),
            equal_offset_at_all_lengths=True,
            stimulus_hashes_reconstructed=True,
            permutation_turn_multisets_and_suffix_verified=True,
        )
    put(
        OUT / "independent_verification.json",
        dict(
            device={k: device[k] for k in ("device", "device_id", "bus", "nvml_mib")},
            margins=results,
            temporal=time,
        ),
    )
