"""Replay compact measurements and history-matching gates over every acquired lane."""

from .common import *
from .graph import no_self
from .statistics import estimate


def run(args, device):
    fs = {f["id"]: f for f in read(DATA / "families.json")}
    menu = read(OUT / "instrument.json")
    n = menu["size"]
    records = {}
    nearest = read(OUT / "features/text.json")["prior_semantic_nearest"]
    nearby = tensor([row["cosine"] for row in nearest]).max(1).values
    cutoff = float(nearby[:16].quantile(0.75))
    relatively_distant = {
        row["family"] for row, value in zip(nearest, nearby.tolist()) if value <= cutoff
    }
    for m in CFG["models"]:
        counts = {}
        errors = []
        minimum = []
        largest = []
        peaks = []
        strata = {}
        for lane in ("core", "within", "lags"):
            totals = {}
            lanetime = []
            naturals = {}
            histories = 0
            for base in sorted((OUT / lane / m).glob("N*.json")):
                meta = read(base)
                f = fs[base.stem]
                rows = meta["rows"]
                assert (
                    meta["model"] == m
                    and meta["family"] == base.stem
                    and meta["split"] == f["split"]
                    and meta["lane"] == lane
                )
                assert (
                    meta["device"]["device_id"] == device["device_id"]
                    and meta["precision"] == "fp32"
                    and not meta["tf32"]
                )
                bundle = load_arrays(base.with_suffix(".npz"))
                p, b = bundle["p"], bundle["bins"]
                assert p.shape == (len(rows), n, len(menu["words"])) and b.shape == (
                    len(rows),
                    n,
                    32,
                )
                assert torch.isfinite(p).all() and torch.isfinite(b).all()
                minimum.append(p.min())
                largest.append(p.sum(-1).max())
                errors.append((p.sum(-1) + b.sum(-1) - 1).abs().amax())
                assert p.min() >= 0 and b.min() >= -2e-12
                pairs = {}
                ex = []
                calls = set()
                for row in rows:
                    key = (row["wording"], row["lag"])
                    proof = tuple(
                        str(row[k])
                        for k in (
                            "multiset",
                            "turns",
                            "ending",
                            "anchor_offset",
                            "end_offset",
                            "probe_offsets",
                        )
                    )
                    assert pairs.setdefault(key, proof) == proof
                    assert (key, row["arm"]) not in calls
                    calls.add((key, row["arm"]))
                    obs = row["natural"]
                    assert obs["exact"] == (obs["ids"] == obs["expected"] and obs["stopped"])
                    ex.append(obs["exact"])
                assert len(pairs) * 2 == len(rows) and len(calls) == len(rows)
                histories += len(rows)
                split = f["split"]
                totals[split] = totals.get(split, 0) + 1
                naturals[split] = naturals.get(split, 0) + int(all(ex))
                lanetime.append(meta["seconds"])
                peaks.append(meta["peak_mib"])
            counts[lane] = dict(
                families=totals,
                all_cells_natural=naturals,
                histories=histories,
                measured_seconds=float(tensor(lanetime).sum()),
            )
        assert counts["core"]["families"] == {
            "development": 16,
            "validation": 16,
            "evaluation": 160,
        }
        assert counts["within"]["families"] == counts["lags"]["families"] == {"evaluation": 8}
        assert float(torch.stack(errors).max()) < 2e-12
        pri = read(OUT / "primary.json")[m]
        key = pri["choices"]["graph"]
        from persona_associations.io import read_rows

        z = [
            r
            for r in read_rows(OUT / "tables" / (m + "_primary.csv"))
            if r["method"] == key and r["natural"] == "True"
        ]
        for name, test in (
            ("lower_prior_similarity", lambda f: f["id"] in relatively_distant),
            ("all_english", lambda f: f["id"] not in ("N083", "N111")),
            ("nemo_source", lambda f: f["source"] == "nemo"),
            ("small_source", lambda f: f["source"] == "small"),
            ("same_domain", lambda f: f["domains"][0] == f["domains"][1]),
            ("different_domain", lambda f: f["domains"][0] != f["domains"][1]),
            ("triangle_anchor", lambda f: f["index"] % 2 == 0),
            ("digit_anchor", lambda f: f["index"] % 2 == 1),
        ):
            strata[name] = estimate(
                tensor([float(r["accuracy"]) for r in z if test(fs[r["family"]])])
            )
        neutral = load_arrays(OUT / "calibration" / (m + ".npz"))["a"]
        off = ~torch.eye(n, device=GPU, dtype=torch.bool)
        records[m] = dict(
            lanes=counts,
            maximum_conservation_error=float(torch.stack(errors).max()),
            minimum_named_event=float(torch.stack(minimum).min()),
            maximum_rectangle_mass=float(torch.stack(largest).max()),
            maximum_peak_allocated_mib=float(tensor(peaks).max()),
            reference_nonself_nonzero=int((neutral[off] > 0).sum()),
            reference_nonself_quantiles=torch.quantile(
                neutral[off], tensor([0, 0.25, 0.5, 0.75, 0.95, 1])
            ).tolist(),
            eligible_strata=strata,
        )
    put(
        OUT / "integrity.json",
        dict(
            physical_device=device["device_id"],
            models=records,
            prior_similarity=dict(
                development_upper_quartile=cutoff,
                evaluation_quantiles=nearby[32:].quantile(tensor([0, 0.25, 0.5, 0.75, 1])).tolist(),
            ),
            coordinates="Natural gating, matched native multiset, offsets, topic turn multiset, and neutral suffix checked per ordering pair.",
        ),
    )
