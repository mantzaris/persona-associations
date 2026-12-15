"""Read back the frozen experiment, factual gates, drift checks, probability laws and repeat cases."""

from .common import *
from .observer import split_views, forecast, measures, direction
from persona_associations.io import read_rows


def screen(m, ids):
    rows = read_rows(OUT / "tables" / ("review_" + m + ".csv"))
    yes = {v["key"]: int(v["yes"]) for v in rows}
    keys = [k for k in yes if k.split("/")[0] in ids and "/fidelity/" in k]
    topics = [k for k in yes if k.split("/")[0] in ids and k.endswith("/topic_pair")]
    return dict(
        fidelity_assessments=len(keys),
        fidelity_accepted=float(tensor([yes[k] for k in keys]).mean()),
        judged_related_topic_fraction=float(tensor([yes[k] for k in topics]).mean()),
        positive_negative_controls=read(OUT / "quality" / (m + ".json"))["rates"],
    )


def model(m, design, fs):
    strict = []
    seconds = []
    temps = []
    peaks = []
    tot = 0
    worst = 0.0
    neg = 0.0
    factual = []
    byid = {f["id"]: f for f in fs}
    allids = list(design["pilots"]) + list(design["assigned"])
    for lane, expected in (
        ("core", allids),
        ("within", design["within"]),
        ("extension", design["extension"]),
    ):
        ne = 64 if lane != "extension" else 8
        folder = OUT / lane / m
        assert sorted(p.stem for p in folder.glob("*.npz")) == sorted(expected)
        assert sorted(p.stem for p in folder.glob("*.json")) == sorted(expected)
        for idx, key in enumerate(expected):
            mat = load_arrays(folder / (key + ".npz"))
            meta = read(folder / (key + ".json"))
            assert (meta["device"]["device_id"], meta["precision"], meta["tf32"]) == (
                "02fceae24e39",
                "fp32",
                False,
            )
            p = mat["p"]
            bins = mat["bins"]
            assert p.shape == (4, ne, ne) and bins.shape == (4, ne, 32)
            err = float((p.sum(-1) + bins.sum(-1) - 1).abs().max())
            minval = float(bins.min())
            assert minval >= -2e-12 and (p >= 0).all() and err < 2e-12
            worst = max(worst, err)
            neg = min(neg, minval)
            tot += 4
            assert sorted(meta["execution_order"]) == [0, 1, 2, 3]
            r = meta["rows"]
            good = all(a["natural"]["exact"] for a in r)
            for lo, hi in ((0, 1), (2, 3)):
                assert all(
                    r[lo][k] == r[hi][k]
                    for k in (
                        "multiset",
                        "turns",
                        "ending",
                        "anchor_offset",
                        "end_offset",
                        "probe_offsets",
                    )
                )
                assert r[lo]["input_digest"] != r[hi]["input_digest"]
            if lane == "core" and key in design["assigned"]:
                strict.append(good)
                factual.extend(v["natural"]["exact"] for v in r)
                seconds.append(meta["seconds"])
                temps.append(meta["temperature_C"])
                peaks.append(meta["peak_mib"])
    chk = {}
    spec = read(OUT / "observers.json")["models"][m]
    book = load_arrays(OUT / "observers" / (m + ".npz"))
    for key in ("U000", design["precision"][0]):
        loc = OUT / "precision" / m / key
        repeat = load_arrays(loc.with_suffix(".npz"))
        data = read(loc.with_suffix(".json"))
        original = load_arrays(OUT / "core" / m / (key + ".npz"))["p"]
        err = float((original - repeat["alternate"]).abs().max())
        assert err == data["full_packing_max"] and max(err, data["direct_max"]) < 3e-4
        chk[key] = {}
        for label, meth in spec["choices"].items():
            eps = read(OUT / "pilot_checks.json")["models"][m]["scores"][label][
                "tolerance"
            ]
            scores = []
            for a in (original, repeat["alternate"]):
                x, y = split_views(contrast(a[None]), book["parts"])
                zz = measures(forecast(x, book, spec["methods"], meth), y)
                scores.append(zz["cos"])
            both = torch.cat(scores)
            chk[key][label] = dict(
                angles=both.tolist(),
                absolute_difference=float(both.diff().abs()[0]),
                tolerance=eps,
                same_decision=bool(direction(both, eps)[0] == direction(both, eps)[1]),
            )
    s = tensor(seconds)
    e = tensor(strict, torch.bool)
    strat = {}
    for name, mask in (
        (
            "nemo",
            tensor(
                [byid[i]["source"] == "nemo" for i in design["assigned"]], torch.bool
            ),
        ),
        (
            "small",
            tensor(
                [byid[i]["source"] == "small" for i in design["assigned"]], torch.bool
            ),
        ),
    ):
        strat[name] = dict(assigned=int(mask.sum()), eligible=int((mask & e).sum()))
    return dict(
        registered=design["n"],
        eligible=int(e.sum()),
        exact_factual_histories=sum(factual),
        factual_histories=len(factual),
        acquisition_histories_including_pilots_and_supplements=tot,
        verified_rows=sum(
            (
                4 * 64 * len(allids),
                4 * 64 * len(design["within"]),
                4 * 8 * len(design["extension"]),
            )
        ),
        maximum_mass_error=worst,
        minimum_complement=neg,
        core_gpu_wall_hours=float(s.sum() / 3600),
        median_seconds=float(s.median()),
        temperature_range=[float(tensor(temps).min()), float(tensor(temps).max())],
        maximum_allocated_mib=float(tensor(peaks).max()),
        source_strata=strat,
        screen=screen(m, set(design["assigned"])),
        repeat=chk,
    )


def run(args, device):
    design = read(OUT / "design.json")
    fs = read(DATA / "families.json")
    freeze = read(OUT / "freeze.json")
    receipt = read(OUT / "opening.json")
    assert (
        receipt["observations"] == 0
        and receipt["local"] == receipt["remote"]
        and receipt["freeze_sha256"] == file_hash(OUT / "freeze.json")
    )
    for path, expected in freeze["operands"].items():
        assert file_hash(ROOT / path) == expected, path
    models = {m: model(m, design, fs) for m in MODELS}
    for stage in ("archive", "fresh"):
        candidates = read(OUT / ("compression_" + stage + ".json"))["rows"]
        budgets = read(OUT / ("bitmatched_" + stage + ".json"))["models"]
        for m in MODELS:
            ref = next(r for r in candidates if r["model"] == m and r["method"] == "co_dc"
                       and r["k"] == 8 and r["lane"] == "same_cues")
            duplicate = budgets[m]["methods"]["co_dc_8"]
            assert (duplicate["shared_bits"], duplicate["dynamic_coordinates"]) == (384, 64)
            assert duplicate["accuracy"] == ref["accuracy"] and duplicate["n"] == ref["n"]
            fields = ("cosine", "mse", "decoder_bits")
            assert torch.allclose(tensor([duplicate[k] for k in fields]), tensor([ref[k] for k in fields]),
                                  atol=2e-12, rtol=2e-10)
    put(
        OUT / "integrity.json",
        dict(
            device=device,
            registered_operands=len(freeze["operands"]),
            registration=receipt["local"],
            models=models,
            topics=len({t for f in fs for t in f["topics"]}),
            families=len(fs),
        ),
    )
