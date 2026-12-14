"""Reconstruct all prior evaluation families with independently decomposed matching scores."""

import re
from phase4.cohort import Family
from phase4.design import PRIMARY, original
from phase4.study import aggregate, rect
from .common import *


def run(args, device):
    prior = {(x["model"], x["family"]): x for x in read_rows(PREV / "family_estimates.csv")}
    menu = read(PREV / "panel.json")["words"]
    info = read(PREV / "calibration.json")["models"]
    fs = [f for f in read(ROOT / "data/phase4/families.json") if f["split"] == "evaluation"]
    rows = []
    edge_rows = []
    cases = {}
    cross = {}
    for m in ("qwen", "phi", "nemo"):
        for f in fs[: 8 if m == "nemo" else len(fs)]:
            g = Family(m, f)
            old = prior[m, f["id"]]

            def load(field):
                return torch.stack(
                    [torch.stack([g.get(a, r, field=field) for a in PRIMARY]) for r in (0, 1)]
                )

            allp = load("p")
            p = allp[:, :2]
            bins = load("bins")[:, :2]
            e = decomposition(p)
            v = e.sum(-1)
            margin = v.sum()
            ds = upper(rdm(allp))
            y = list(p.flatten(0, 1))
            comm = matching(*[aggregate(x, info[m]) for x in y], h2)
            spec = [torch.linalg.svdvals(rect(x, info[m])) for x in y]
            sm = matching(*spec, lambda a, b: (a - b).square().mean())
            edgecorr = corr((p[0, 0] - p[0, 1]).flatten(), (p[1, 0] - p[1, 1]).flatten())
            checks = [
                (margin, "matching_margin"),
                (corr(*ds), "order_RDM_rewrite_corr"),
                (comm, "community_margin"),
                (sm, "spectral_margin"),
                (edgecorr, "signed_correlation"),
            ]
            for a, k in checks:
                assert abs(float(a) - float(old[k])) < 1e-10, (m, f["id"], k)
            lex = set(
                re.findall(
                    r"[a-z]+", " ".join(" ".join(q) for r in (0, 1) for q in original(f, r)).lower()
                )
            )
            b = bounds(p, bins)
            one = bounds(p, bins.sum(-1, keepdim=True))
            drop = margin - v
            largest = v.abs().argmax()
            abs_v = v.abs().sum()
            row = dict(
                model=m,
                family=f["id"],
                topic=" / ".join(d["topic"] for d in f["domains"]),
                natural=g.eligible(),
                margin=float(margin),
                rdm_correlation=float(corr(*ds)),
                community=float(comm),
                spectral=float(sm),
                signed_edges=float(edgecorr),
                generic=float(old["generic_margin"]),
                positive=float(e.clamp_min(0).sum()),
                negative=float(e.clamp_max(0).sum()),
                named=float(e[:, :-1].sum()),
                residual=float(e[:, -1].sum()),
                without_residual_correct=bool(e[:, :-1].sum() > 0),
                effective_cues=float(abs_v.square() / v.square().sum().clamp_min(1e-30)),
                cancellation=float(1 - margin.abs() / abs_v.clamp_min(1e-30)),
                dominant_cue=CORE[int(largest)],
                dominant_absolute_share=float(v.abs().max() / abs_v.clamp_min(1e-30)),
                all_single_cue_deletions_same=bool((drop.sign() == margin.sign()).all()),
                edge_deletions_reversing=int(((margin - e).sign() != margin.sign()).sum()),
                overlap_cues=" ".join(c for c in CORE if c in lex),
                lower=float(b[0]),
                upper=float(b[1]),
                single_lower=float(one[0]),
                single_upper=float(one[1]),
                alternate_anchor_cosine=old["alternate_anchor_cosine"],
                alternate_probe_cosine=old["alternate_probe_cosine"],
                calibrated_edge_error=info[m]["precision"]["per_edge_max"],
            )
            rows.append(row)
            if g.eligible():
                cross[m, f["id"]] = float(margin)
            for j, c in enumerate(CORE):
                names = menu[c] + ["<other>"]
                cells = list(range(len(names) - 1)) + [-1]
                z = coarsen(p)
                for w, k in zip(names, cells):
                    edge_rows.append(
                        dict(
                            model=m,
                            family=f["id"],
                            cue=c,
                            response=w,
                            lexical_cue=c in lex,
                            lexical_word=w in lex,
                            p_AB1=float(z[0, 0, j, k]),
                            p_BA1=float(z[0, 1, j, k]),
                            p_AB2=float(z[1, 0, j, k]),
                            p_BA2=float(z[1, 1, j, k]),
                            contribution=float(e[j, k]),
                            cue_contribution=float(v[j]),
                            without_cue=float(drop[j]),
                            without_edge=float(margin - e[j, k]),
                        )
                    )
            if f["id"] in ("F31", "F27"):
                cases[m + f["id"]] = dict(
                    summary=row,
                    rdms=ds.tolist(),
                    exchanges=[original(f, r) for r in (0, 1)],
                    cues=v.tolist(),
                )
    shared = [f["id"] for f in fs if all((m, f["id"]) in cross for m in ("qwen", "phi"))]
    x, y = [tensor([cross[m, i] for i in shared]) for m in ("qwen", "phi")]
    write_rows(OUT / "discovery/families.csv", rows)
    dump_gz(OUT / "discovery/edges.csv.gz", edge_rows)
    put(
        OUT / "discovery/verification.json",
        dict(
            device=device,
            reference=BASE,
            cases=cases,
            common=len(shared),
            margin_correlation=float(corr(x, y)),
            discordant=[i for j, i in enumerate(shared) if x[j].sign() != y[j].sign()],
            observations=len(rows),
            edges=len(edge_rows),
        ),
    )
    print("reconstructed", len(rows), "model-families", len(edge_rows), "contributions")
