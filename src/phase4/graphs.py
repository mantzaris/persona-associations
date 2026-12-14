"""Dense measured square networks, shared coordinates, native exports and probability attributes."""

import csv, gzip, io, math, xml.etree.ElementTree as ET
from .common import *

COLORS = ["#167A77", "#BC6447", "#486B9C", "#957248", "#805C89", "#628253"]
NET = OUT / "networks"


def square(model, lag=8):
    data = []
    meta = None
    for r in (0, 1) if lag == 8 else (0,):
        for arm in ("AB", "BA"):
            p = OUT / "squares" / model / f"F10_{lag}_{r}_{arm}"
            meta = read(p.with_suffix(".json"))
            data.append(load_arrays(p.with_suffix(".npz"))["p"])
    return meta["nodes"], torch.stack(data)


def layout(p):
    n = len(p)
    off = p.clone()
    off.fill_diagonal_(0)
    aff = (off + off.T) / 2
    degree = aff.sum(1).clamp_min(1e-12)
    norm = aff / torch.sqrt(degree[:, None] * degree[None, :])
    val, vec = torch.linalg.eigh(norm)
    z = vec[:, -6:]
    z = z * torch.where(z.gather(0, z.abs().argmax(0)[None]) >= 0, 1.0, -1.0)
    z = torch.nn.functional.normalize(z, dim=1)
    centers = [int(degree.argmax())]
    for j in range(1, 6):
        centers.append(int(torch.cdist(z, z[centers]).amin(1).argmax()))
    means = z[centers].clone()
    for step in range(40):
        membership = torch.cdist(z, means).argmin(1)
        means = torch.stack(
            [z[membership == j].mean(0) if (membership == j).any() else means[j] for j in range(6)]
        )
    ang = 2 * math.pi * torch.arange(6, device=GPU, dtype=torch.double) / 6
    centers = torch.stack((ang.cos(), ang.sin()), 1)
    gen = torch.Generator(device=GPU).manual_seed(SEED)
    xy = centers[membership] + 0.37 * torch.randn(n, 2, device=GPU, dtype=torch.double, generator=gen)
    for t in range(240):
        d = xy[:, None] - xy[None, :]
        ds = d.square().sum(-1).clamp_min(0.001)
        repel = 0.035 * (d / (ds[:, :, None] ** 1.43)).sum(1)
        attraction = -(d * aff.sqrt()[:, :, None]).sum(1)
        f = repel + 0.80 * attraction + 0.36 * (centers[membership] - xy) - 0.12 * xy
        step = 0.045 * (1 - 0.86 * t / 240)
        xy += step * f / f.norm(dim=1, keepdim=True).clamp_min(1.0)
    xy -= xy.mean(0)
    xy /= xy.abs().amax(0).clamp_min(0.01)
    return xy, membership


def k_mask(x, k):
    n = len(x)
    off = x.clone()
    off.fill_diagonal_(-torch.inf)
    mask = torch.zeros_like(x, dtype=torch.bool)
    return mask.scatter_(1, off.topk(min(k, n - 1), dim=1).indices, True)


def create_gexf(name, nodes, xy, groups, incoming, p, mask, weight, error, extra, write_table=True):
    NET.mkdir(parents=True, exist_ok=True)
    namespace = "http://www.gexf.net/1.2draft"
    viz = "http://www.gexf.net/1.2draft/viz"
    ET.register_namespace("viz", viz)
    root = ET.Element("gexf", xmlns=namespace, version="1.2")
    graph = ET.SubElement(root, "graph", mode="static", defaultedgetype="directed")

    def attrs(kind, fields):
        a = ET.SubElement(graph, "attributes", {"class": kind})
        for k, t in fields:
            ET.SubElement(a, "attribute", id=k, title=k, type=t)

    def att(node, mapping):
        e = ET.SubElement(node, "attvalues")
        for k, v in mapping.items():
            ET.SubElement(
                e, "attvalue", {"for": k, "value": format(v, ".12g") if isinstance(v, float) else str(v)}
            )

    attrs(
        "node",
        [
            ("x", "double"),
            ("y", "double"),
            ("incoming", "double"),
            ("community", "integer"),
            ("role", "string"),
        ],
    )
    keys = [
        "AB",
        "BA",
        "B_minus_A",
        "AB_minus_BA",
        "rewrite2_AB",
        "rewrite2_BA",
        "captured_AB",
        "captured_BA",
        "rewrite2_captured_AB",
        "rewrite2_captured_BA",
        "edge_error",
    ]
    if len(p) == 2:
        keys = [k for k in keys if not k.startswith("rewrite2_")]
    attrs("edge", [(k, "double") for k in keys])
    v = ET.SubElement(graph, "nodes")
    for i, (word, coords, g, inc) in enumerate(
        zip(nodes, xy.tolist(), groups.tolist(), incoming.tolist())
    ):
        z = ET.SubElement(v, "node", id=f"n{i}", label=word)
        xx, yy = coords
        att(z, dict(x=xx, y=yy, incoming=inc, community=g, role="elicited cue and measured response"))
        color = COLORS[g % len(COLORS)].lstrip("#")
        rgb = [str(int(color[j : j + 2], 16)) for j in (0, 2, 4)]
        ET.SubElement(z, "{" + viz + "}color", r=rgb[0], g=rgb[1], b=rgb[2])
        ET.SubElement(z, "{" + viz + "}position", x=f"{xx * 500:.6f}", y=f"{yy * 500:.6f}", z="0")
        ET.SubElement(z, "{" + viz + "}size", value=f"{3 + math.sqrt(max(0, inc)):.6f}")
    e = ET.SubElement(graph, "edges")
    rows = []
    aa, bb = p[:2]
    aa2, bb2 = p[-2:]
    ma = aa.sum(1)
    mb = bb.sum(1)
    ma2 = aa2.sum(1)
    mb2 = bb2.sum(1)
    for edge, (i, j) in enumerate(mask.nonzero().tolist()):
        assert i != j
        w = float(weight[i, j])
        diff = float(aa[i, j] - bb[i, j])
        vals = dict(
            AB=float(aa[i, j]),
            BA=float(bb[i, j]),
            B_minus_A=diff,
            AB_minus_BA=diff,
            rewrite2_AB=float(aa2[i, j]),
            rewrite2_BA=float(bb2[i, j]),
            captured_AB=float(ma[i]),
            captured_BA=float(mb[i]),
            rewrite2_captured_AB=float(ma2[i]),
            rewrite2_captured_BA=float(mb2[i]),
            edge_error=error,
        )
        z = ET.SubElement(e, "edge", id=str(edge), source=f"n{i}", target=f"n{j}", weight=f"{w:.12g}")
        vals = {k: vals[k] for k in keys}
        att(z, vals)
        rows.append(dict(source=nodes[i], target=nodes[j], weight=w, **vals))
    body = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    filename = name + (".gexf.gz" if len(rows) > 3000 else ".gexf")
    path = NET / filename
    if filename.endswith(".gz"):
        with path.open("wb") as f, gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0) as zipf:
            zipf.write(body)
    else:
        path.write_bytes(body)
    if write_table and rows:
        dump_gz(NET / (name + "_edges.csv.gz"), rows)
    return dict(
        file=filename,
        nodes=len(nodes),
        edges=len(rows),
        weight=extra,
        native_preview=name in ("qwen_AB", "qwen_BA"),
        natural_anchor="F10, main factual anchor; neutral lag is encoded in time filenames and fixed at eight otherwise",
    )


def build():
    cal = read(OUT / "calibration.json")["models"]
    names, p = square("qwen")
    names2, phi = square("phi")
    assert names == names2
    shared = (p.mean(0) + phi.mean(0)) / 2
    xy, comm = layout(shared)
    incoming = shared.sum(0)
    exports = []
    write_rows(
        NET / "coordinates.csv",
        [
            dict(
                word=w,
                x=float(xy[i, 0]),
                y=float(xy[i, 1]),
                community=int(comm[i]),
                incoming=float(incoming[i]),
            )
            for i, w in enumerate(names)
        ],
    )
    summary = {}
    for model in ("qwen", "phi", "nemo"):
        nodes, v = square(model)
        n = len(nodes)
        assert nodes == names[:n]
        err = cal[model]["precision"]["per_edge_max"]
        a, b, aa, bb = v
        u = k_mask(a, 3) | k_mask(b, 3)
        off = ~torch.eye(n, device=GPU, dtype=torch.bool)
        diff = a - b
        rep = aa - bb
        above = (diff.abs() > 2 * err) & off
        both = above & (rep.abs() > 2 * err) & (diff.sign() == rep.sign())
        display = both & k_mask(torch.minimum(diff.abs(), rep.abs()), 2)
        for tag, mask, w, lab in (
            ("AB", u, a, "absolute AB probability"),
            ("BA", u, b, "absolute BA probability"),
            (
                "reproducible",
                display,
                diff.abs(),
                "absolute size of a signed AB minus BA change supported in both wordings",
            ),
            ("complete", off, (a + b) / 2, "mean of both first-wording absolute probabilities"),
        ):
            exports.append(
                create_gexf(
                    model + "_" + tag,
                    nodes,
                    xy[:n],
                    comm[:n],
                    incoming[:n],
                    v,
                    mask,
                    w,
                    err,
                    lab,
                    write_table=tag != "complete",
                )
            )
        summary[model] = dict(
            nodes=n,
            nonself=n * (n - 1),
            above_floor=int(above.sum()),
            same_sign_both_above_floor=int(both.sum()),
            display_edges=int(display.sum()),
            paired_display_edges=int(u.sum()),
            edge_error=err,
            mean_mass=float(v.sum(-1).mean()),
            max_absolute_change=float(diff[off].abs().max()),
        )
    for lag in (0, 8, 32):
        ns, v = square("qwen", lag)
        ns, v = ns[:32], v[:, :32, :32]
        n = len(ns)
        mask = k_mask((v[0] - v[1]).abs(), 2)
        exports.append(
            create_gexf(
                f"qwen_time_{lag:02}",
                ns,
                xy[:n],
                comm[:n],
                incoming[:n],
                v,
                mask,
                (v[0] - v[1]).abs(),
                cal["qwen"]["precision"]["per_edge_max"],
                "absolute AB minus BA in the first wording; extra wording attributes are included only at lag eight",
            )
        )
    put(NET / "exports.json", exports)
    put(NET / "graph_summary.json", summary)
    return names, xy, comm, incoming, summary
