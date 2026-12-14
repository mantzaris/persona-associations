"""Independent numerical audit of complete event sets and the shared rows of the two scoring runs."""

from .common import *
from .material import CORE, OLD
from . import theory


def extrema(p, q):
    remaining = [(1 - x.sum(1, keepdim=True)).clamp_min(0) for x in (p, q)]
    zero = torch.zeros_like(remaining[0])
    shared = [torch.cat((x, t, zero), 1) for x, t in zip((p, q), remaining)]
    disjoint = [shared[0], torch.cat((q, zero, remaining[1]), 1)]
    oracle = torch.stack((*theory.tv_bounds(p, q), *theory.hellinger_bounds(p, q)))

    def tv(pair):
        return (pair[0] - pair[1]).abs().sum(1) / 2

    def h2(pair):
        return (pair[0].sqrt() - pair[1].sqrt()).square().sum(1) / 2

    attained = torch.stack((tv(shared), tv(disjoint), h2(shared), h2(disjoint)))
    return float((oracle - attained).abs().max())


def heldout_inventory(model):
    limit = 20 if model == "nemo" else 28
    ordinary = {
        f"P{i:02}_{d}_{sign}_{r}_0_ordinary"
        for i in range(12, limit)
        for d in range(3)
        for sign in (-1, 1)
        for r in range(2)
    }
    advice = {}
    for coder in ("qwen", "phi"):
        rows = read_rows(OUT / "advice" / f"{coder}_{model}_evaluate.csv")
        assert len(rows) == len(ordinary) and {row["id"] for row in rows} == ordinary
        advice[coder] = len(rows)
    counts = dict(polarity_histories=len(ordinary), heldout_advice_per_coder=advice)
    if model == "nemo":
        return counts
    base = OUT / "assay" / model
    for label, anchor_id, kind in (
        ("alternate_anchor", 1, "ordinary"),
        ("shuffle", 0, "shuffle"),
        ("reset", 0, "reset"),
    ):
        ids = (
            {f"P{i:02}_0_0_0_0_reset" for i in range(12, 16)}
            if kind == "reset"
            else {
                f"P{i:02}_{d}_{s}_{r}_{anchor_id}_{kind}"
                for i in range(12, 16)
                for d in range(3)
                for s in (-1, 1)
                for r in (0, 1)
            }
        )
        paths = list(base.glob(f"*_{anchor_id}_{kind}.json"))
        assert {p.stem for p in paths} == ids
        native = [read(p)["anchor"] for p in paths]
        counts[label] = dict(
            total=len(ids), exact=sum(a["terminated"] and a["ids"] == a["canonical"] for a in native)
        )
    expected = {(cue, s, r, rep) for cue in CORE for s in (-1, 1) for r in range(2) for rep in range(8)}
    seeds = set()
    count = 0
    for i in range(12, 16):
        for d in range(3):
            trial = read(OUT / "frequencies" / model / f"P{i:02}_{d}.json")
            assert (trial["family"], trial["dimension"], trial["temperature"]) == (f"P{i:02}", d, 1.0)
            rows = trial["records"]
            assert len(rows) == len(expected)
            assert {(row["cue"], row["sign"], row["rewrite"], row["rep"]) for row in rows} == expected
            case_seeds = {row["seed"] for row in rows}
            assert len(case_seeds) == 32 and not seeds.intersection(case_seeds)
            seeds.update(case_seeds)
            count += len(rows)
    counts.update(temperature_one_responses=count, temperature_one_batch_seeds=len(seeds))
    return counts


def run():
    v = read(OUT / "vocabulary.json")
    mass = read(OUT / "dictionary_mass_summary.json")
    audits = {}
    for m in ("qwen", "phi", "nemo"):
        event_file = read(OUT / f"events_{m}.json")
        reg = event_file["events"]
        extra = read(OUT / "dictionary_mass" / m / "additional_events.json")
        assert not reg.keys() & extra.keys()
        reg.update(extra)
        paths = set()
        for event in reg.values():
            for seq in event:
                value = tuple(seq)
                assert value[-1] == event_file["terminator"] and value not in paths
                paths.add(value)
        means = {}
        max_mass = []
        above = 0
        for k in ("validation1", "validation2", "validation3"):
            root = OUT / "dictionary_mass" / m / k
            meta = read(root.with_suffix(".json"))
            assert meta["cues"] == CORE
            ids = {word: j for j, word in enumerate(meta["terms"])}
            p = load_arrays(root.with_suffix(".npz"))["logp"].double().exp()
            total = p.sum(1)
            max_mass.append(float(total.max()))
            above += int((total > 1 + 1e-6).sum())
            for name, words in (("old", OLD), ("scored", v["targets"]), ("organic", v["union"])):
                means.setdefault(name, []).append(p[:, [ids[w] for w in words]].sum(1))
        discrepancy = max(
            abs(float(torch.cat(raw).mean()) - mass[m][k]["mean_mass"]["mean"])
            for k, raw in means.items()
        )
        assert discrepancy < 1e-12
        audits[m] = dict(
            heldout_inventory=heldout_inventory(m),
            disjoint_native_paths=len(paths),
            distinct_named_events=len(reg),
            full_dictionary_max_row_sum=max(max_mass),
            full_dictionary_rows_over_one_at_1e_6=above,
            independent_mass_mean_error=discrepancy,
        )
        if m == "nemo":
            continue
        errors = []
        signs = []
        rawmax = []
        over = 0
        mathematical = []
        for r in range(2):
            main = []
            enlarged = []
            ps = []
            for sign in (-1, 1):
                base = OUT / "large" / f"{m}_{sign}_{r}"
                big = load_arrays(base.with_suffix(".npz"))["logp"].double().exp()
                large_meta = read(base.with_suffix(".json"))
                names = large_meta["targets"]
                common = [w for w in v["targets"] if w in names]
                sel = [v["targets"].index(w) for w in common]
                raw = OUT / "assay" / m / f"P12_0_{sign}_{r}_0_ordinary"
                native = read(raw.with_suffix(".json"))["anchor"]
                assert (
                    native["ids"] == large_meta["anchor"]["ids"]
                    and native["answer_offset"] == large_meta["anchor"]["answer_offset"]
                )
                main.append(load_arrays(raw.with_suffix(".npz"))["logp"].double().exp()[:, sel])
                enlarged.append(big[[names.index(c) for c in CORE]][:, [names.index(w) for w in common]])
                errors.append(enlarged[-1] - main[-1])
                ps.append(big)
                sums = big.sum(-1)
                rawmax.append(float(sums.max()))
                over += int((sums > 1 + 1e-6).sum())
            signs.append((enlarged[1] - enlarged[0]).sign() == (main[1] - main[0]).sign())
            mathematical.append(extrema(*ps))
        err = torch.stack(errors)
        audits[m]["large_vs_repeated_P12"] = dict(
            shared_cues=len(CORE),
            shared_words=len(common),
            polarity_wording_cells=4,
            cells_compared=err.numel(),
            probability_rms=float(err.square().mean().sqrt()),
            probability_abs_p95=float(err.abs().quantile(0.95)),
            probability_max_error=float(err.abs().max()),
            contrast_sign_agreement=float(torch.stack(signs).double().mean()),
            maximum_row_sum=max(rawmax),
            rows_over_one_at_1e_6=over,
            attained_TV_H2_endpoint_max_discrepancy=max(mathematical),
        )
    put(OUT / "score_implementation_audit.json", audits)
