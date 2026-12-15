"""Verify exported probabilities, graph labels and displayed forecasts against compact acquisitions."""

import csv
import gzip
import xml.etree.ElementTree as ET

from .common import CFG, GPU, OUT, load_arrays, put, read, tensor, torch

CONDITIONS = ("neutral", "w1_AB", "w1_BA", "w2_AB", "w2_BA")


def check_ledger(path, laws, deltas, cues, words):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    cindex = {s: i for i, s in enumerate(cues)}
    windex = {s: i for i, s in enumerate(words)}
    coords = [
        (CONDITIONS.index(r["condition"]), cindex[r["source"]], windex[r["destination"]])
        for r in rows
    ]
    assert len(set(coords)) == len(rows) == laws.numel()
    selected = tensor(coords, torch.long).T.unbind()
    values = tensor([[float(r["absolute"]), float(r["AB_minus_BA"])] for r in rows])
    assert torch.equal(laws[selected], values[:, 0]) and torch.equal(
        deltas[selected], values[:, 1]
    ), path
    return len(rows)


def check_graph(path, expected, delta, reference, words, layout, readable):
    with gzip.open(path, "rb") as src:
        doc = ET.parse(src)
    graph = doc.find(".//{*}graph")
    assert graph.attrib["defaultedgetype"] == "directed"
    nodes = sorted(graph.findall(".//{*}node"), key=lambda x: int(x.get("id")))
    assert [node.get("label") for node in nodes] == words
    cols = [
        {a.get("for"): a.get("value") for a in node.findall(".//{*}attvalue")} for node in nodes
    ]
    for row, original in zip(cols, layout):
        assert (
            row["x"] == original["x"]
            and row["y"] == original["y"]
            and row["community"] == original["display_community"]
        )
    attrs = tensor(
        [
            [
                float(r[k])
                for k in (
                    "incoming",
                    "outgoing",
                    "self_probability",
                    "residual",
                    "reference_community",
                )
            ]
            for r in cols
        ]
    )
    expected_attrs = torch.stack(
        (
            expected.sum(0) - expected.diag(),
            expected.sum(1) - expected.diag(),
            expected.diag(),
            1 - expected.sum(1),
            reference["comm"].double(),
        ),
        1,
    )
    assert torch.allclose(attrs, expected_attrs, atol=3e-15, rtol=0), path
    edges = graph.findall(".//{*}edge")
    indices = [(int(e.get("source")), int(e.get("target"))) for e in edges]
    assert len(set(indices)) == len(edges)
    i, j = tensor(indices, torch.long).T
    view = torch.zeros_like(expected, dtype=torch.bool)
    view[i, j] = True
    if readable:
        strength = reference["a"].clone()
        strength.fill_diagonal_(float("-inf"))
        expected_view = torch.zeros_like(view).scatter_(1, strength.topk(4, dim=1).indices, True)
    else:
        expected_view = ~torch.eye(len(words), device=GPU, dtype=torch.bool)
    assert torch.equal(view, expected_view), path
    observed = tensor(
        [[float(e.get("weight")), float(e.find(".//{*}attvalue").get("value"))] for e in edges]
    )
    assert torch.equal(observed[:, 0], expected[i, j]) and torch.equal(
        observed[:, 1], delta[i, j]
    ), path
    return len(edges)


def check_cases(model, cases, ref, vocab):
    fit = read(OUT / "calibration" / (model + ".json"))
    key = fit["choices"]["graph"]
    method, mode = key.split(".")
    source, target = ref["parts"][0]
    idx = {w: i for i, w in enumerate(vocab)}
    row_number = {cue: i for i, cue in enumerate(target.tolist())}
    source_number = {cue: i for i, cue in enumerate(source.tolist())}
    w = ref["W_" + method][0]
    a = ref["a"]
    amplitude = (a + 1e-4).pow(0.25) if mode == "neutral_gain" else torch.ones_like(a)
    errors = []
    rows = 0
    paths = 0
    for case in cases:
        p = load_arrays(OUT / "core" / model / (case["family"] + ".npz"))["p"][..., : len(vocab)]
        top_p, top_word = p.max(-1)
        leaders = case["named_leaders"]
        assert leaders["cue"] == "key"
        j = idx[leaders["cue"]]
        assert leaders["leading_words"] == [vocab[k] for k in top_word[:, j].tolist()]
        assert torch.equal(tensor(leaders["probabilities"]), top_p[:, j])
        assert leaders["same_leader_per_wording"] == [
            int((top_word[lo] == top_word[lo + 1]).sum()) for lo in (0, 2)
        ]
        q = p.sqrt()
        dx, dy = q[0] - q[1], q[2] - q[3]
        forecast = (
            ((dx[source] / amplitude[source]).T @ w.T).T * amplitude[target] * fit["scales"][key]
        )
        for row in case["predictions"]:
            i, k = idx[row["cue"]], idx[row["response"]]
            assert torch.equal(tensor(row["p"]), p[:, i, k])
            errors.extend(
                [
                    (forecast[row_number[i], k] - row["predicted"]).abs(),
                    (dy[i, k] - row["actual"]).abs(),
                ]
            )
            rows += 1
        for sign, path in case["displayed_paths"].items():
            first = next(row for row in case["predictions"] if row["kind"] == sign)
            assert (first["cue"], first["response"]) == (path["target"], path["response"])
            i, j, k = (idx[path[field]] for field in ("target", "source", "response"))
            terms = (
                fit["scales"][key]
                * w[row_number[i]]
                * dx[source, k]
                * amplitude[i, k]
                / amplitude[source, k]
            )
            assert int(source[terms.abs().argmax()]) == j
            assert (float(dy[i, k] * forecast[row_number[i], k]) > 0) == (sign == "agreement")
            assert torch.equal(p[:2, j, k], tensor(path["source_probabilities"]))
            assert torch.equal(p[2:, i, k], tensor(path["target_probabilities"]))
            for field, observed in (
                ("weight", w[row_number[i], source_number[j]]),
                ("neutral_edge", a[i, j]),
                ("source_change", dx[j, k]),
                ("target_change", dy[i, k]),
                ("source_term", terms[source_number[j]]),
                ("predicted", forecast[row_number[i], k]),
            ):
                errors.append((observed - path[field]).abs())
            paths += 1
        assert len(case["displayed_paths"]) == (2 if case["role"] == "prospective" else 0)
        tr = case["triple"]
        i, j, k = (idx[tr[field]] for field in ("target", "source", "response"))
        weight = w[row_number[i], source_number[j]]
        term = fit["scales"][key] * weight * dx[j, k] / amplitude[j, k] * amplitude[i, k] * dy[i, k]
        actual = (
            weight,
            a[i, j],
            dx[j, k],
            dy[i, k],
            forecast[row_number[i], k],
            term,
            (forecast * dy[target]).mean(),
        )
        fields = (
            "weight",
            "neutral_edge",
            "source_change",
            "target_change",
            "predicted",
            "product",
            "all_triples_score",
        )
        errors.extend((v - tr[field]).abs() for v, field in zip(actual, fields))
    largest = float(torch.stack(errors).max())
    assert largest < 2e-13, (model, largest)
    return dict(
        case_selections=len(cases),
        printed_edge_rows=rows,
        verified_illustrated_paths=paths,
        verified_key_leaders=4 * len(cases),
        max_case_coordinate_error=largest,
    )


def run(args, device):
    folder = OUT / "networks"
    menu = read(OUT / "instrument.json")
    words = menu["cues"]
    n = len(words)
    extra = menu["words"][n:]
    with (folder / "layout.csv").open(newline="") as src:
        layout = list(csv.DictReader(src))
    assert [r["concept"] for r in layout] == words
    cases = read(folder / "cases.json")
    index = read(folder / "index.json")
    result = {}
    for model in CFG["models"]:
        neutral = torch.stack(
            [load_arrays(OUT / "reference" / model / f"neutral_{j}.npz")["p"] for j in range(4)]
        ).mean(0)
        original = load_arrays(OUT / "core" / model / "N032.npz")["p"]
        laws = torch.cat((neutral[None], original))
        a, b = original[0] - original[1], original[2] - original[3]
        deltas = torch.stack((torch.zeros_like(a), a, a, b, b))
        ref = load_arrays(OUT / "calibration" / (model + ".npz"))
        hits = {}
        for g in index:
            fname = g["file"]
            if fname.startswith(model + "_"):
                part = fname.removeprefix(model + "_").removesuffix(".gexf.gz")
                cond, detail = part.rsplit("_", 1)
                c = CONDITIONS.index(cond)
                hits[fname] = check_graph(
                    folder / fname,
                    laws[c, :, :n],
                    deltas[c, :, :n],
                    ref,
                    words,
                    layout,
                    detail == "preview",
                )
        assert len(hits) == 10
        result[model] = dict(
            graphs=hits,
            square_ledger=check_ledger(
                folder / (model + "_directed_edges.csv.gz"),
                laws[:, :, :n],
                deltas[:, :, :n],
                words,
                words,
            ),
            external_ledger=check_ledger(
                folder / (model + "_external_edges.csv.gz"),
                laws[:, :, n:],
                deltas[:, :, n:],
                words,
                extra,
            ),
            **check_cases(model, cases[model], ref, words),
        )
    put(OUT / "export_verification.json", dict(device=device["device_id"], models=result))
