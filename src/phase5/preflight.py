"""Audit stimulus provenance and exercise the complete primary and secondary operands on pilot data."""

from pathlib import Path
from .common import *
from .cohort import Family
from .calibration import text_data
from .inference import primary, geometry
from .secondary import getrows, votes
from .decoding import evaluate
from .design import PRIMARY, ALL, CFG, order, calls


def run(args, device):
    fs = read(DATA / "families.json")
    assert len(fs) == 176 and len(set(t for f in fs for t in f["topics"])) == 352
    pool = {f["id"]: f["topics"] for f in fs}
    oldpairs = []
    for name in ("topics", "additional_topics", "reserved_topics"):
        for line in (ROOT / f"data/stimuli/{name}.txt").read_text().splitlines():
            a = [x.strip().casefold() for x in line.split("|")]
            if len(a) >= 4:
                oldpairs.append(tuple(sorted((a[0], a[2]))))
    oldpairs.extend(
        tuple(sorted(d["topic"].casefold() for d in f["domains"]))
        for f in read(ROOT / "data/phase4/content_cards.json")
    )
    assert not set(oldpairs) & {tuple(sorted(t.casefold() for t in f["topics"])) for f in fs}
    src = read(DATA / "literary_source.json")
    book = ROOT / ".local/phase4/public_domain/11.txt"
    content = " ".join(book.read_text().split())
    assert (
        file_hash(book) == src["sha256"]
        and src["question"] in content
        and src["reply_fragment"] in content
    )
    for f in fs:
        assert len({tuple(order(f, arm)) for arm in ALL}) == 8
        for version in f["versions"]:
            assert len(version) == 2 and all(len(z) == 3 for z in version)
            assert all(
                isinstance(s, str) and s.strip() for side in version for row in side for s in row["qa"]
            )
    fit = read(OUT / "calibration/fit.json")
    weights = load_arrays(OUT / "calibration/weights.npz")
    text, ix = text_data()
    tm = read(OUT / "text/features.json")
    ratings, review = votes()
    out = {}
    for m in ("qwen", "phi"):
        groups = [Family(m, f) for f in fs[:16]]
        assert all(g.meta["split"] in ("development", "validation") for g in groups)
        pars = {
            k: weights[m + "_" + k]
            for k in ("scale", "coef", "rect", "communities", "baseline", "schedule")
        }
        pars.update(threshold=fit[m]["distant_threshold"], precision=fit[m]["precision"])
        checked = [getrows(m, g, pars, tm, text, ix, ratings)[0] for g in groups[:2]]
        score = evaluate(*groups[0].get(arms=ALL), 33, fit[m]["temperature"])
        # Synthetic matched-strata positive and null fixtures retain whole four-condition vectors.
        k = 96
        z = torch.randn(k, 6, device=GPU, generator=rng(71), dtype=torch.double)
        fake = [dict(id=str(i), index=i, domains=["a", "b"]) for i in range(k)]
        geo = geometry(torch.stack((z, z), 1), fake)
        assert geo["gain"]["mean"] > 0.5 and geo["permutation_p"] < 0.001
        out[m] = dict(
            development_rows_checked=len(checked),
            count_eight_histories=score["k"],
            geometry_fixture_p=geo["permutation_p"],
            development_natural=sum(g.eligible() for g in groups[:8]),
            validation_natural=sum(g.eligible() for g in groups[8:]),
            planned_core_cells=sum(len(calls(f, m, "core")) for f in fs[16:]),
        )
    put(
        OUT / "calibration/preflight.json",
        dict(
            models=out,
            review=review,
            distinct_topics=352,
            evaluation_families=160,
            old_pairs_checked=len(oldpairs),
            previous_pair_collisions=0,
            human_control_verified=True,
            device=device,
        ),
    )
