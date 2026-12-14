"""Validate all compact acquisitions and factual gates independently of the statistical decisions."""

from .common import *
from .cohort import Family
from .design import CFG, calls, PRIMARY


def run(args, device):
    fs = read(DATA / "families.json")
    result = {}
    primary = read(OUT / "primary.json")
    eligibility = []
    token_distances = []
    for model in ("qwen", "phi", "nemo"):
        for lane in ("core",) if model == "nemo" else ("core", "pool", "dense"):
            subject = fs[16:]
            if model == "nemo":
                subject = subject[: CFG["nemo_families"]]
            if lane == "pool":
                subject = subject[: CFG["expanded_families"]]
            if lane == "dense":
                subject = subject[:1]
            mass, minimal, captured, exact = [], [], [], []
            anchor_lengths = {}
            native_end_ids = set()
            histories = 0
            resources = []
            for f in subject:
                g = Family(model, f, lane)
                rows = g.meta["rows"]
                if (
                    lane == "core"
                    and model in ("qwen", "phi")
                    and f["index"] < 16 + CFG["temporal_families"]
                ):
                    ai = f["index"] % 2
                    pr = (f["index"] // 2) % 2

                    def offset(writer, lag, suffix):
                        return rows[g.idx[writer, "AB", lag, ai, pr, suffix]][
                            "q_offset"
                        ]

                    conditions = [(lag, "standard") for lag in CFG["lags"]]
                    if f["index"] < 16 + CFG["control_families"]:
                        conditions += [(8, s) for s in ("long", "related", "literary")]
                    for lag, suffix in conditions:
                        kw = dict(arms=PRIMARY[:2], lag=lag, suffix=suffix)
                        native = [
                            offset(writer, lag, suffix) - offset(writer, 0, "standard")
                            for writer in (0, 1)
                        ]
                        z = g.get(**kw)
                        law = coarsen(z)
                        token_distances.append(
                            dict(
                                model=model,
                                family=f["id"],
                                lag=lag,
                                suffix=suffix,
                                writer1_added_native_tokens=native[0],
                                writer2_added_native_tokens=native[1],
                                natural=g.eligible(**kw),
                                mean_tv=float(
                                    (law[:, 0] - law[:, 1]).abs().sum(-1).mean() / 2
                                ),
                                margin=float(decomposition(z).sum()),
                            )
                        )
                if lane == "core":
                    cells = [rows[k] for group in g.indices() for k in group]
                    failed = [
                        f"{row['call'][0]}/{row['call'][1]}"
                        for row in cells
                        if not row["exact"]
                    ]
                    h2 = primary[model]["natural"]["h2"]
                    identified = f["id"] in h2.get("matched_ids", [])
                    assert (not failed) == (f["id"] in primary[model]["natural"]["ids"])
                    eligibility.append(
                        dict(
                            model=model,
                            family=f["id"],
                            schedule=f["index"] % 16,
                            same_domain=f["domains"][0] == f["domains"][1],
                            missing_natural_cells=" ".join(failed),
                            natural=not failed,
                            supplied=True,
                            geometry_comparison=identified,
                            geometry_exclusion="noncanonical digit"
                            if failed
                            else ""
                            if identified
                            else "singleton design stratum",
                        )
                    )
                planned = calls(f, model, lane)
                assert [tuple(r["call"]) for r in rows] == planned
                assert g.meta["split"] == "evaluation" and g.meta["tf32"] is False
                assert g.meta["device"]["device_id"] == device["device_id"]
                assert g.meta["precision"] == ("bf16" if model == "nemo" else "fp32")
                p = g.arr["p"]
                b = g.arr["bins"]
                assert p.dtype == b.dtype == torch.float64
                assert p.shape[:2] == b.shape[:2] == (len(rows), len(g.meta["cues"]))
                assert (
                    b.shape[-1] == 32
                    and torch.isfinite(p).all()
                    and torch.isfinite(b).all()
                )
                assert p.amin() >= 0 and b.amin() >= -2e-12
                valid = (
                    torch.arange(p.shape[-1], device=GPU)[None, :]
                    < tensor([len(q) for q in g.meta["menus"]], torch.long)[:, None]
                )
                assert not torch.any(p.masked_select(~valid))
                mass.append((p.sum(-1) + b.sum(-1) - 1).abs().amax())
                minimal.append(b.amin())
                captured.append(p.sum(-1).mean())
                exact.extend(r["exact"] for r in rows)
                histories += len(rows)
                resources.append(
                    [g.meta["seconds"], g.meta["peak_mib"], g.meta["temperature_C"]]
                )
                equal = {}
                paired = {}
                core = Family(model, f) if lane != "core" else g
                for r in rows:
                    wr, arm, lag, anchor, prompt, suffix = r["call"]
                    assert r["exact"] == (
                        r["terminated"] and r["natural"] == r["canonical"]
                    )
                    assert (
                        r["q_offset"]
                        <= r["answer_offset"]
                        < r["end_offset"]
                        < min(r["probe_offsets"])
                    )
                    assert r["canonical"] and len(r["probe_offsets"]) == len(
                        g.meta["cues"]
                    )
                    native_end_ids.add(r["canonical"][-1])
                    anchor_lengths.setdefault(anchor, set()).add(tuple(r["canonical"]))
                    if arm != "neutral":
                        invariants = tuple(
                            r[k]
                            for k in (
                                "native_multiset",
                                "turn_multiset",
                                "suffix",
                                "q_offset",
                                "answer_offset",
                                "end_offset",
                                "probe_offsets",
                            )
                        )
                        assert (
                            equal.setdefault(
                                (wr, lag, anchor, prompt, suffix), invariants
                            )
                            == invariants
                        )
                        if suffix != "related":
                            assert (
                                paired.setdefault((lag, suffix), r["suffix"])
                                == r["suffix"]
                            )
                    if lane != "core":
                        other = core.meta["rows"][core.idx[tuple(r["call"])]]
                        for k in (
                            "prefix_hash",
                            "turn_multiset",
                            "suffix",
                            "answer_offset",
                            "end_offset",
                            "canonical",
                            "natural",
                        ):
                            assert other[k] == r[k], (model, lane, f["id"], k)
            assert len(native_end_ids) == 1 and all(
                len(x) == 1 for x in anchor_lengths.values()
            )
            maxerr = float(torch.stack(mass).max())
            assert maxerr < 2e-12
            rr = tensor(resources)
            result[model + "/" + lane] = dict(
                families=len(subject),
                history_cells=histories,
                native_exact=int(tensor(exact).sum()),
                max_conservation_error=maxerr,
                minimum_raw_residual_bin=float(torch.stack(minimal).min()),
                mean_family_named_mass=float(torch.stack(captured).mean()),
                canonical_ids={
                    str(k): list(next(iter(v)))
                    for k, v in sorted(anchor_lengths.items())
                },
                compute_seconds=float(rr[:, 0].sum()),
                peak_mib=float(rr[:, 1].max()),
                max_temperature_C=int(rr[:, 2].max()),
            )
    for model in ("qwen", "phi"):
        diffs, collapse = [], []
        for f in fs[16 : 16 + CFG["access_families"]]:
            path = OUT / "access" / model / f["id"]
            md = read(path.with_suffix(".json"))
            arr = load_arrays(path.with_suffix(".npz"))
            assert (
                md["valid"]
                and len(md["rows"]) == 2 * 4 * 7
                and arr["hidden"].shape[:2] == (2, 4)
            )
            base = Family(model, f).get()
            diffs.append((arr["full"] - base).abs().max())
            collapse.append(
                torch.stack(
                    [(arr[k] - arr[k][:, :1]).abs().max() for k in ("neutral", "both")]
                )
            )
        v = torch.stack(collapse).amax(0)
        assert torch.stack(diffs).max() < 1e-4 and v.max() < 1e-4
        result[model + "/access"] = dict(
            families=len(diffs),
            max_core_discrepancy=float(torch.stack(diffs).max()),
            neutral_invariance=float(v[0]),
            both_invariance=float(v[1]),
        )
    write_rows(OUT / "tables/eligibility.csv", eligibility)
    write_rows(OUT / "tables/native_lags.csv", token_distances)
    put(OUT / "coverage.json", dict(device=device["device_id"], runs=result))
