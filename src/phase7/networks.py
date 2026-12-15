"""Lossless directed graph exports, common coordinates, and measured case illustrations."""

import gzip
import io
import csv
import xml.etree.ElementTree as ET
from .common import *
from .observer import split_views, forecast, measures
from .compression import cos
from .inference import cohort
from phase4.design import original, slots, NEUTRAL
from phase6.networks import NS, VIZ, el
from persona_associations.io import read_rows

COLORS = [
    "#24759A",
    "#BB6138",
    "#53825B",
    "#95608F",
    "#9E8532",
    "#557FAD",
    "#AC556B",
    "#647552",
]
FOLDER = OUT / "networks"


def gzip_bytes(path, value):
    with (
        path.open("wb") as h,
        gzip.GzipFile(filename="", mode="wb", fileobj=h, mtime=0) as z,
    ):
        z.write(value)


def compressed_rows(name, rows):
    s = io.StringIO()
    wr = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    wr.writeheader()
    wr.writerows(rows)
    gzip_bytes(FOLDER / name, s.getvalue().encode())


def graph(
    name,
    labels,
    pos,
    source,
    destination,
    absolute,
    effect,
    neutral,
    condition,
    region=None,
    signed=False,
    render=False,
    color_side="source",
):
    n = len(labels)
    assert absolute.shape == effect.shape == (n, n)
    raw = effect.abs() if signed else absolute
    # Gephi weight is nonnegative. The signed measure and absolute probability are independent attributes.
    root = ET.Element("{" + NS + "}gexf", version="1.2")
    g = el(root, "graph", mode="static", defaultedgetype="directed")
    fields = (
        ("source_role", "integer"),
        ("destination_role", "integer"),
        ("x", "double"),
        ("y", "double"),
        ("incoming", "double"),
        ("neutral_incoming", "double"),
        ("self_probability", "double"),
    )
    for group, fs in (
        ("node", fields),
        ("edge", (("signed_change", "double"), ("absolute_probability", "double"))),
    ):
        at = el(g, "attributes", **{"class": group})
        for k, t in fs:
            el(at, "attribute", id=k, title=k, type=t)
    nodes = el(g, "nodes")
    strength = absolute.sum(0)
    nstrength = neutral.sum(0)
    for i, word in enumerate(labels):
        node = el(nodes, "node", id=i, label=word)
        vs = el(node, "attvalues")
        vals = [
            int(source[i]),
            int(destination[i]),
            float(pos[i, 0]),
            float(pos[i, 1]),
            float(strength[i]),
            float(nstrength[i]),
            float(absolute[i, i]),
        ]
        for (k, _), value in zip(fields, vals):
            el(vs, "attvalue", **{"for": k, "value": value})
        color = COLORS[
            int(source[i] if color_side == "source" else destination[i]) % 8
        ].lstrip("#")
        ET.SubElement(
            node,
            "{" + VIZ + "}color",
            {c: str(int(color[j : j + 2], 16)) for c, j in zip("rgb", (0, 2, 4))},
        )
        ET.SubElement(
            node,
            "{" + VIZ + "}position",
            dict(x=str(565 * float(pos[i, 0])), y=str(565 * float(pos[i, 1])), z="0"),
        )
        ET.SubElement(node, "{" + VIZ + "}size", dict(value="10"))
    where = torch.ones_like(raw, dtype=torch.bool) if region is None else region
    rr, cc = torch.where(where)
    edge_values = torch.stack(
        (rr, cc, raw[rr, cc], effect[rr, cc], absolute[rr, cc]), 1
    ).tolist()
    ed = el(g, "edges")
    for j, (r, c, weight, delta, pr) in enumerate(edge_values):
        e = el(ed, "edge", id=j, source=int(r), target=int(c), weight=weight)
        at = el(e, "attvalues")
        for k, x in (("signed_change", delta), ("absolute_probability", pr)):
            el(at, "attvalue", **{"for": k, "value": x})
        if signed:
            if delta == 0:
                red, green, blue = (185, 196, 197)
            else:
                red, green, blue = (184, 84, 61) if delta < 0 else (35, 117, 147)
            ET.SubElement(
                e, "{" + VIZ + "}color", dict(r=str(red), g=str(green), b=str(blue))
            )
    path = FOLDER / (name + ".gexf.gz")
    gzip_bytes(path, ET.tostring(root, encoding="utf-8", xml_declaration=True))
    return dict(
        file=path.name,
        nodes=n,
        edges=len(edge_values),
        self_loops=int(where.diag().sum()),
        condition=condition,
        weight="absolute signed magnitude" if signed else "measured absolute weight",
        color_side=color_side,
        native_preview=render,
    )


def extract_case(m, f, law, spec, book, pop, typ, eligible):
    law = law[..., :64]
    d = contrast(law[None])
    p = book["parts"]
    x, y = split_views(d, p)
    key = spec["choices"]["population"]
    name, mode = key.split(".")
    fit = spec["fits"][key]
    scale = fit["scale"]
    pred = forecast(x, book, spec["methods"], key) * scale
    angle = measures(pred, y)["cos"]
    part = 0
    s, t = p[part]
    target = y[0, 0, part]
    guess = pred[0, 0, part]
    l, r = book[name + "_l"][part], book[name + "_r"][part]
    op = l @ r
    coords = torch.arange(32, device=GPU)
    off = coords[:, None] != coords[None, :]
    examples = []
    for typ_edge, flag in (
        ("same_sign", guess * target > 0),
        ("opposite_sign", guess * target < 0),
    ):
        mask = off & flag
        if not mask.any():
            continue
        ib = int((guess.abs() * target.abs()).masked_fill(~mask, -1).argmax())
        a, b = divmod(ib, 32)
        contrib = (
            x[0, 0, part]
            / book["source_gain_" + mode][part]
            * op[:, ib].reshape(32, 32)
            * book["target_gain_" + mode][part, a, b]
            * scale
        )
        sa, sb = divmod(int(contrib.abs().argmax()), 32)
        assert abs(float(contrib.sum() - guess[a, b])) < 1e-12
        si, sj, ti, tj = map(int, (s[sa], s[sb], t[a], t[b]))
        basis = spec["methods"][name]["basis_key"]
        urole = pop[basis + "_u"].argmax(1)
        vrole = pop[basis + "_v"].argmax(1)
        examples.append(
            dict(
                edge_kind=typ_edge,
                source_roles=[int(urole[si]), int(vrole[sj])],
                target_roles=[int(urole[ti]), int(vrole[tj])],
                source=[WORDS[si], WORDS[sj]],
                target=[WORDS[ti], WORDS[tj]],
                source_ab=float(law[0, si, sj]),
                source_ba=float(law[1, si, sj]),
                target_ab=float(law[2, ti, tj]),
                target_ba=float(law[3, ti, tj]),
                predicted_sqrt=float(guess[a, b]),
                actual_sqrt=float(target[a, b]),
                strongest_source_contribution=float(contrib[sa, sb]),
                source_indices=[si, sj],
                target_indices=[ti, tj],
            )
        )
    sq = law.sqrt().unflatten(0, (2, 2))
    signed = sq[:, 0] - sq[:, 1]
    words = []
    for cue in ("banana", "key", "memory", "chef", "piano", "river", "clock", "scale"):
        i = WORDS.index(cue)
        parts = signed[:, i]
        weight = parts.prod(0).abs()
        weight[i] = -1
        j = int(weight.argmax())
        words.append(
            dict(
                cue=cue,
                response=WORDS[j],
                probabilities=law[:, i, j].tolist(),
                signed_sqrt=parts[:, j].tolist(),
                delta_percentage_points=(
                    100 * (law[::2, i, j] - law[1::2, i, j])
                ).tolist(),
            )
        )
    uu, vv = [pop["co_dc_8_" + q] for q in ("u", "v")]
    shape = (uu / uu.sum(0).sqrt()).T @ signed @ (vv / vv.sum(0).sqrt())
    i = f["index"]
    turns = [[[a, b] for a, b in original(f, w)] for w in (0, 1)]
    common = [list(NEUTRAL[(i * 3 + j) % len(NEUTRAL)]) for j in range(8)]
    return dict(
        type=typ,
        id=f["id"],
        topics=f["topics"],
        eligible=eligible,
        angle=float(angle),
        key=key,
        samecue_edge_cos=float(cos(signed[0].flatten(), signed[1].flatten())),
        samecue_role_cos=float(cos(shape[0].flatten(), shape[1].flatten())),
        examples=examples,
        concepts=words,
        wordings=turns,
        order_ab=slots(i, "AB"),
        order_ba=slots(i, "BA"),
        common_followup=common,
        factual=read(ROOT / "configs/phase4.json")["anchors"][i % 2],
        partition={
            "observed": [WORDS[j] for j in s.tolist()],
            "target": [WORDS[j] for j in t.tolist()],
        },
    ), dict(
        observed=x[0, 0, part],
        actual=target,
        predicted=guess,
        core_laws=law,
        source=s,
        target=t,
        block_contrast=shape,
    )


def run(args, device):
    FOLDER.mkdir(exist_ok=True, parents=True)
    coords = read_rows(V6 / "networks/layout.csv")
    assert [r["concept"] for r in coords] == WORDS
    pos = tensor([[float(q["x"]), float(q["y"])] for q in coords])
    tables = []
    index = []
    dictionary = {}
    ids = read(OUT / "design.json")["assigned"]
    family = {f["id"]: f for f in read(DATA / "families.json")}
    hist = {f["id"]: f for f in read(D6 / "families.json")}
    by_model = {m: read(OUT / "observers.json")["models"][m] for m in MODELS}
    for m in MODELS:
        p, elig = cohort(m, "core", ids)
        pop = load_arrays(OUT / "population" / (m + ".npz"))
        a = load_arrays(V6 / "calibration" / (m + ".npz"))["a"]
        book = load_arrays(OUT / "observers" / (m + ".npz"))
        spec = by_model[m]
        x, y = split_views(contrast(p), book["parts"])
        key = spec["choices"]["population"]
        scores = measures(forecast(x, book, spec["methods"], key), y)["cos"]
        ii = torch.where(elig)[0]
        seq = ii[scores[ii].argsort(stable=True)]
        caseids = [
            ("assigned", 0),
            ("largest_positive", int(seq[-1])),
            ("median", int(seq[len(seq) // 2])),
            ("most_reversed", int(seq[0])),
        ]
        cases = []
        arrays = {}
        for typ, j in caseids:
            c, ar = extract_case(
                m, family[ids[j]], p[j], spec, book, pop, typ, bool(elig[j])
            )
            cases.append(c)
            if typ == "assigned" or typ == "most_reversed":
                arrays.update({typ + "_" + s: x for s, x in ar.items()})
        historical = load_arrays(V6 / "core" / m / "N133.npz")["p"]
        valid = all(
            q["natural"]["exact"] for q in read(V6 / "core" / m / "N133.json")["rows"]
        )
        c, ar = extract_case(
            m, hist["N133"], historical, spec, book, pop, "historically_selected", valid
        )
        cases.append(c)
        dictionary[m] = cases
        s0, t0 = [pop["co_dc_8_" + q].argmax(1) for q in ("u", "v")]
        u, v = [pop["co_dc_8_" + q] for q in ("u", "v")]
        b, e = [pop["co_dc_8_" + q] for q in ("b", "e")]
        z = a.sum(1)[:, None] * (u @ b @ e)
        arrays.update(
            neutral=a,
            block_prediction=z,
            neutral_residual=a - z,
            block_conditional=b,
            sorted_cues=s0.argsort(stable=True),
            sorted_responses=t0.argsort(stable=True),
            source_roles=s0,
            target_roles=t0,
            layout=pos,
        )
        square = p[0, ..., :64]
        delta = square.unflatten(0, (2, 2))[:, 0] - square.unflatten(0, (2, 2))[:, 1]
        signmatch = delta.prod(0) > 0
        reproducible = signmatch * delta.sign().mean(0) * delta.prod(0).abs().sqrt()
        arrays["reproducible_change"] = reproducible
        backbone = a.clone()
        backbone.fill_diagonal_(-1.0)
        visible = torch.zeros_like(a, dtype=torch.bool).scatter_(
            1, backbone.topk(3, dim=1).indices, True
        )
        arrays["neutral_display_edges"] = visible
        for axis in ("u", "v"):
            for small, large in ((4, 8), (8, 12), (12, 16)):
                uu = pop[f"nested_{small}_{axis}"]
                vv = pop[f"nested_{large}_{axis}"]
                arrays[f"hierarchy_{axis}_{small}_{large}"] = uu.T @ vv
        case_sign = arrays["assigned_block_contrast"].mean(0)
        arrays["assigned_block_mean"] = case_sign
        arrays["assigned_raw_delta"] = delta[0]
        data = []
        histsets = [
            ("neutral", a, torch.zeros_like(a)),
            ("w1_AB", square[0], delta[0]),
            ("w1_BA", square[1], delta[0]),
            ("w2_AB", square[2], delta[1]),
            ("w2_BA", square[3], delta[1]),
        ]
        for tag, mat, ds in histsets:
            index.append(
                graph(
                    m + "_" + tag,
                    WORDS,
                    pos,
                    s0,
                    t0,
                    mat,
                    ds,
                    a,
                    tag,
                    render=(tag in ("neutral", "w1_AB", "w1_BA")),
                )
            )
            zz = torch.stack((mat.flatten(), ds.flatten()), 1).tolist()
            data.extend(
                dict(
                    condition=tag,
                    source=WORDS[i // 64],
                    target=WORDS[i % 64],
                    probability=q,
                    signed_change=d,
                )
                for i, (q, d) in enumerate(zz)
            )
        index.append(
            graph(
                m + "_neutral_backbone",
                WORDS,
                pos,
                s0,
                t0,
                a,
                torch.zeros_like(a),
                a,
                "fixed top-three nonself neutral edges per cue",
                visible,
                render=True,
            )
        )
        index.append(
            graph(
                m + "_signed_backbone",
                WORDS,
                pos,
                s0,
                t0,
                square.mean(0),
                reproducible,
                a,
                "signed change on independent neutral display edges",
                visible,
                signed=True,
                render=True,
            )
        )
        index.append(
            graph(
                m + "_neutral_incoming_roles",
                WORDS,
                pos,
                s0,
                t0,
                a,
                torch.zeros_like(a),
                a,
                "neutral destination coloring",
                render=True,
                color_side="destination",
            )
        )
        index.append(
            graph(
                m + "_reproducible",
                WORDS,
                pos,
                s0,
                t0,
                square.mean(0),
                reproducible,
                a,
                "signed agreement across two rewrites",
                signed=True,
                render=True,
            )
        )
        # Distinct source and destination copies make directed co-block roles unambiguous.
        zeros = torch.zeros(16, 16, device=GPU, dtype=torch.double)
        bw = zeros.clone()
        bw[:8, 8:] = b
        ds = zeros.clone()
        ds[:8, 8:] = case_sign
        mask = torch.zeros_like(bw, dtype=torch.bool)
        mask[:8, 8:] = True
        role = torch.arange(16, device=GPU) % 8
        line = torch.linspace(-1.15, 1.15, 8, device=GPU)
        bp = torch.stack(
            (tensor([-1.0] * 8 + [1.0] * 8), torch.cat((line, line)).double()), 1
        )
        labels = [
            w + str(i + 1) for w in ("Cue role ", "Response role ") for i in range(8)
        ]
        index.append(
            graph(
                m + "_blocks",
                labels,
                bp,
                role,
                role,
                bw,
                ds,
                bw,
                "conditional population interactions",
                mask,
            )
        )
        compressed_rows(m + "_directed_edges.csv.gz", data)
        for i, w in enumerate(WORDS):
            tables.append(
                dict(
                    model=m,
                    concept=w,
                    x=float(pos[i, 0]),
                    y=float(pos[i, 1]),
                    source_role=int(s0[i]),
                    destination_role=int(t0[i]),
                    cue_strength=float(a[i].sum()),
                    destination_strength=float(a[:, i].sum()),
                    capture=float(a[i].sum()),
                    selected_source=int(
                        pop[spec["methods"][key.split(".")[0]]["basis_key"] + "_u"][
                            i
                        ].argmax()
                    ),
                    selected_destination=int(
                        pop[spec["methods"][key.split(".")[0]]["basis_key"] + "_v"][
                            i
                        ].argmax()
                    ),
                )
            )
        checkpoint(FOLDER / (m + "_plates.npz"), **arrays)
    write_rows(FOLDER / "node_attributes.csv", tables)
    write_rows(FOLDER / "layout.csv", coords)
    put(FOLDER / "index.json", index)
    put(FOLDER / "cases.json", dictionary)
