"""Measured 64-concept squares and native directed-graph exports with shared coordinates."""

import gzip
import math
import xml.etree.ElementTree as ET
from phase4.graphs import layout, k_mask, COLORS
from .cohort import Family
from .common import *


def export(path, names, xy, com, incoming, p, mask, weights, eps):
    namespace = "http://www.gexf.net/1.2draft"
    viz = namespace + "/viz"
    ET.register_namespace("viz", viz)
    root = ET.Element("gexf", xmlns=namespace, version="1.2")
    graph = ET.SubElement(root, "graph", mode="static", defaultedgetype="directed")

    def declare(kind, fields):
        block = ET.SubElement(graph, "attributes", {"class": kind})
        for name, typ in fields:
            ET.SubElement(block, "attribute", id=name, title=name, type=typ)

    def attributes(obj, vals):
        block = ET.SubElement(obj, "attvalues")
        for k, v in vals.items():
            ET.SubElement(block, "attvalue", {"for": k, "value": str(v)})

    declare(
        "node",
        [
            ("x", "double"),
            ("y", "double"),
            ("incoming", "double"),
            ("community", "integer"),
        ],
    )
    fields = ["AB1", "BA1", "AB2", "BA2", "B_minus_A", "contribution"]
    declare("edge", [(k, "double") for k in fields] + [("category", "string")])
    nodes = ET.SubElement(graph, "nodes")
    for j, (name, (x, y), c, inc) in enumerate(
        zip(names, xy.tolist(), com.tolist(), incoming.tolist())
    ):
        obj = ET.SubElement(nodes, "node", id=str(j), label=name)
        attributes(obj, dict(x=x, y=y, incoming=inc, community=c))
        rgb = COLORS[c % len(COLORS)].lstrip("#")
        ET.SubElement(
            obj,
            "{" + viz + "}color",
            **{k: str(int(rgb[s : s + 2], 16)) for k, s in zip("rgb", (0, 2, 4))},
        )
        ET.SubElement(
            obj, "{" + viz + "}position", x=str(x * 500), y=str(y * 500), z="0"
        )
        ET.SubElement(obj, "{" + viz + "}size", value=str(3 + math.sqrt(inc)))
    e = decomposition(p)[..., :-1]
    d = p[:, 0] - p[:, 1]
    sig = (d.abs() > eps).all(0)
    cats = torch.where(
        ~sig, 0, torch.where((d > 0).all(0), 1, torch.where((d < 0).all(0), 2, 3))
    )
    nameset = (
        "below sensitivity",
        "reproducible strengthening",
        "reproducible weakening",
        "opposite directions",
    )
    idx = mask.nonzero()
    i, j = idx.T
    values = torch.stack([*p.flatten(0, 1), -d[0], e, weights, cats.double()])[
        :, i, j
    ].T.tolist()
    edges = ET.SubElement(graph, "edges")
    rows = []
    for eid, ((u, v), row) in enumerate(zip(idx.tolist(), values)):
        attr = dict(zip(fields, row[:6]), category=nameset[int(row[7])])
        ob = ET.SubElement(
            edges, "edge", id=str(eid), source=str(u), target=str(v), weight=str(row[6])
        )
        attributes(ob, attr)
        rows.append(dict(cue=names[u], response=names[v], weight=row[6], **attr))
    body = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        with (
            path.open("wb") as stream,
            gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as gz,
        ):
            gz.write(body)
    else:
        path.write_bytes(body)
    return rows


def run(args, device):
    f = read(DATA / "families.json")[16]
    groups = [Family(m, f, "dense") for m in ("qwen", "phi")]
    names = groups[0].meta["cues"]
    assert names == groups[1].meta["cues"] and len(names) == 64
    laws = [g.get(arms=("AB", "BA")) for g in groups]
    base = torch.stack(laws).mean((0, 1, 2))
    xy, com = layout(base)
    incoming = base.sum(0)
    checkpoint(OUT / "networks/layout.npz", xy=xy, communities=com, incoming=incoming)
    off = ~torch.eye(len(names), device=GPU, dtype=torch.bool)
    exports = []
    for m, p in zip(("qwen", "phi"), laws):
        precision = read(OUT / f"precision/{m}_P000.json")
        eps = 2 * max(precision["direct_max"], precision["batch_cache_max"])
        value = p.mean((0, 1))
        chosen = k_mask(value, 4)
        for kind, mask, weight in (
            ("complete", off, value),
            ("preview", chosen, value),
        ):
            file = m + "_" + kind + (".gexf.gz" if kind == "complete" else ".gexf")
            rows = export(
                OUT / "networks" / file, names, xy, com, incoming, p, mask, weight, eps
            )
            if kind == "complete":
                dump_gz(OUT / f"networks/{m}_edges.csv.gz", rows)
            exports.append(
                dict(
                    file=file,
                    nodes=len(names),
                    edges=len(rows),
                    native_preview=kind == "preview",
                    family=f["id"],
                    row_weight="mean absolute complete probability across four cells",
                    cue_normalizer=len(names),
                )
            )
    put(OUT / "networks/exports.json", exports)
