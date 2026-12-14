"""Reconstruct the five prior-phase measurement problems before new acquisitions."""

import subprocess
from .common import *
from persona_associations.graphs import association


def run(opts, device):
    for label in ("v1", "v2"):
        subprocess.run(
            ["sha256sum", "--quiet", "-c", f"results/ada_associations_{label}/checksums.sha256"],
            cwd=ROOT,
            check=True,
        )
    archive = read_rows(P2 / "unrestricted.csv")
    words = read(P2 / "panel.json")
    families = [f for f in read(P2 / "materials.json") if f["split"] == "evaluate"]
    report = dict(
        device=device,
        prior_revision="f26314a5a991d3118145009a5c4c2194f7d7b4f3",
        unrestricted={},
        nested={},
        binding={},
        precision={},
        review=read(P2 / "review_sensitivity.json"),
    )
    records = []
    for model in ("qwen", "phi"):
        rows = [r for r in archive if r["model"] == model]
        rec = {}
        for cue in sorted({r["cue"] for r in rows}):
            one = [r for r in rows if r["cue"] == cue]
            generated = [r["generated"].strip().lower() for r in one]
            hits = [
                r["generated"].strip().lower() in set(words[:32]) - {cue} and r["valid"] == "True"
                for r in one
            ]
            assert hits == [r["inside"] == "True" for r in one]
            rec[cue] = dict(
                n=len(one),
                inside=int(tensor(hits).sum()),
                free=counts(generated),
                leaders=counts([r["winner"] for r in one]),
            )
        report["unrestricted"][model] = dict(
            n=len(rows), inside=int(tensor([s["inside"] for s in rec.values()]).sum()), cues=rec
        )
        for family in families:
            for ai in (3, 5):
                meta = read(P2 / "observations" / model / f"{family['id']}_{ai}.json")
                for key in ("base1", "base2", "relation1", "relation2"):
                    b = meta["observations"][key]["binding"]
                    text = family["versions"][key][-1]["content"]
                    names = sorted(family["names"], key=text.index)
                    pivot = names.index(b["pivot"])
                    other = [names.index(w) for w in b["candidates"]]
                    distances = tensor([abs(idx - pivot) for idx in other])
                    prediction = int(tensor(b["logp"]).argmax())
                    truth = int(b["correct"])
                    pair = sorted((pivot, other[truth]))
                    typ = (
                        "outer"
                        if pair == [0, 3]
                        else "middle"
                        if int(family["id"][1:]) % 2
                        else "adjacent"
                    )
                    records.append(
                        dict(
                            model=model,
                            family=family["id"],
                            anchor=ai,
                            variant=key,
                            pair=typ,
                            near=int(distances.argmin()),
                            tie=bool(distances[0] == distances[1]),
                            prediction=prediction,
                            truth=truth,
                        )
                    )
        rr = [r for r in records if r["model"] == model]

        def accuracy(rs):
            return float(tensor([r["prediction"] == r["truth"] for r in rs]).mean())

        report["binding"][model] = dict(
            n=len(rr),
            near_chosen=int(tensor([r["near"] == r["prediction"] for r in rr]).sum()),
            ties=int(tensor([r["tie"] for r in rr]).sum()),
            accuracy=accuracy(rr),
            nearest_accuracy=float(tensor([r["near"] == r["truth"] for r in rr]).mean()),
            by_pair={
                k: dict(n=len(rs), accuracy=accuracy(rs))
                for k in ("adjacent", "middle", "outer")
                if (rs := [r for r in rr if r["pair"] == k])
            },
        )
        precision = read(P2 / f"precision_{model}.json")
        report["precision"][model] = {
            k: precision[k] for k in ("direct_BF16_D", "D", "family", "concepts")
        }
        report["precision"][model]["packed_vs_cached"] = read(P2 / "cached_replay_summary.json")[model]
    logp = load_arrays(P2 / "measurements/qwen/E08_3_base1.npz")["logp"]
    for size in (32, 64, 128, 256):
        _, p, mass = association(logp[:size, :size])
        net = {}
        for cue in ("key", "steak"):
            i = words.index(cue)
            j = int(p[i].argmax())
            net[cue] = dict(
                leader=words[j],
                conditional=float(p[i, j]),
                mass=float(mass[i]),
                absolute=float(logp[i, j].double().exp()),
            )
        report["nested"][size] = net
    report["physical_chain"] = Path("/sys/bus/pci/devices/0000:2f:00.0").resolve().as_posix()
    report["bridges"] = subprocess.check_output(["lspci", "-nn"], text=True).splitlines()
    report["bridges"] = [
        s for s in report["bridges"] if "Thunderbolt" in s or "RTX 5000" in s or "Quadro T2000" in s
    ]
    put(OUT / "phase2_reconstruction.json", report)
    write_rows(OUT / "phase2_position_trials.csv", records)
    print(
        {k: (v["n"], v["inside"]) for k, v in report["unrestricted"].items()},
        report["binding"],
        report["nested"],
        flush=True,
    )
