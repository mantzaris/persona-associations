"""Measured directed edges, cross-condition fixed layout and interpretable case ledgers."""

import gzip
import xml.etree.ElementTree as ET
from persona_associations.io import write_rows, read_rows
from phase2.common import dump_gz
from phase4.design import original, slots
from .graph import *
from .network_stats import roles, block_mean, cosine_rows
from .common import *

COLORS = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#A567A5",
    "#A58216",
    "#4D81A5",
    "#93534F",
    "#587442",
    "#8D6A9F",
    "#7C6645",
]
NS = "http://www.gexf.net/1.2draft"
VIZ = NS + "/viz"
ET.register_namespace("", NS)
ET.register_namespace("viz", VIZ)


def el(parent, tag, **atts):
    return ET.SubElement(parent, "{" + NS + "}" + tag, {k: str(v) for k, v in atts.items()})


def layout(a, grp):
    # One neutral, layered layout for both architectures and every history.
    ng = int(grp.max()) + 1
    sizes = torch.bincount(grp, minlength=ng).double()
    order = sizes.argsort(descending=True, stable=True)
    phases = torch.arange(ng, device=GPU, dtype=torch.double) * 2 * torch.pi / ng
    centers = torch.zeros(ng, 2, device=GPU, dtype=torch.double)
    centers[order] = torch.stack((phases.cos() * 1.48, phases.sin()), 1)
    pos = centers[grp].clone()
    for k in range(ng):
        ix = torch.where(grp == k)[0]
        seq = torch.arange(len(ix), device=GPU, dtype=torch.double)
        angle = seq * 2.399963
        radius = 0.13 * (seq + 0.5).sqrt()
        pos[ix] += radius[:, None] * torch.stack((angle.cos(), angle.sin()), 1)
    w = no_self(a + a.T)
    w = w / w.sum(1, keepdim=True).clamp_min(1e-20)
    for _ in range(260):
        diff = pos[:, None, :] - pos[None, :, :]
        r = diff.norm(dim=-1).clamp_min(0.045)
        repel = (diff / r[:, :, None].pow(3)).sum(1) * 0.0019
        spring = (w[:, :, None] * diff).sum(1) * -0.055
        pos += 0.10 * (repel + spring + 0.23 * (centers[grp] - pos))
    pos -= pos.mean(0)
    return pos / pos.abs().amax(0) * tensor([1.5, 1.0])


def selections(m, fs, margin, community, edge, eligible):
    idx = torch.where(eligible)[0]
    ordered = idx[margin[idx].argsort(stable=True)]
    extra = community - edge
    ids = [
        ("prospective", 0),
        ("largest_positive", int(ordered[-1])),
        ("most_reversed", int(ordered[0])),
        ("median", int(ordered[len(ordered) // 2])),
        ("near_tie", int(idx[margin[idx].abs().argmin()])),
        ("community_over_edge", int(idx[extra[idx].argmax()])),
    ]
    return [dict(role=k, family=fs[i]["id"], index=i) for k, i in ids]


def export_graph(
    folder, name, a, words, pos, groups, role, rowtail, diff, selection, reference_groups
):
    mask = ~torch.eye(len(a), device=GPU, dtype=torch.bool)
    i, j = torch.where(mask)
    if selection is not None:
        good = selection[i, j]
        i = i[good]
        j = j[good]
    node_rows = []
    for k, word in enumerate(words):
        node_rows.append(
            dict(
                id=k,
                concept=word,
                community=int(groups[k]),
                reference_community=int(reference_groups[k]),
                x=float(pos[k, 0]),
                y=float(pos[k, 1]),
                incoming=float(a[:, k].sum() - a[k, k]),
                neutral_incoming=float(role["in_strength"][k]),
                outgoing=float(a[k].sum() - a[k, k]),
                participation=float(role["participation"][k]),
                self_probability=float(a[k, k]),
                residual=float(rowtail[k]),
            )
        )
    root = ET.Element("{" + NS + "}gexf", version="1.2")
    graph = el(root, "graph", mode="static", defaultedgetype="directed")
    att = el(graph, "attributes", **{"class": "node"})
    fields = (
        "community",
        "reference_community",
        "x",
        "y",
        "incoming",
        "neutral_incoming",
        "outgoing",
        "participation",
        "self_probability",
        "residual",
    )
    for key in fields:
        el(
            att,
            "attribute",
            id=key,
            title=key,
            type="integer" if key in ("community", "reference_community") else "double",
        )
    att = el(graph, "attributes", **{"class": "edge"})
    el(att, "attribute", id="delta", title="AB minus BA", type="double")
    nodes = el(graph, "nodes")
    for row in node_rows:
        k = row["id"]
        node = el(nodes, "node", id=k, label=words[k])
        vals = el(node, "attvalues")
        for key in fields:
            el(vals, "attvalue", **{"for": key, "value": row[key]})
        color = COLORS[row["community"] % len(COLORS)].strip("#")
        ET.SubElement(
            node,
            "{" + VIZ + "}color",
            dict(r=str(int(color[:2], 16)), g=str(int(color[2:4], 16)), b=str(int(color[4:], 16))),
        )
        ET.SubElement(
            node, "{" + VIZ + "}position", dict(x=str(800 * row["x"]), y=str(800 * row["y"]), z="0")
        )
        ET.SubElement(
            node, "{" + VIZ + "}size", dict(value=str(9 + 9 * (max(0, row["incoming"]) ** 0.5)))
        )
    edges = el(graph, "edges")
    data = torch.stack((i, j, a[i, j], diff[i, j]), 1).tolist()
    for idx, (u, v, p, d) in enumerate(data):
        edge = el(edges, "edge", id=idx, source=int(u), target=int(v), weight=p)
        el(el(edge, "attvalues"), "attvalue", **{"for": "delta", "value": d})
    target = folder / (name + ".gexf.gz")
    with (
        target.open("wb") as stream,
        gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as gz,
    ):
        gz.write(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    return dict(file=target.name, nodes=len(words), edges=len(data), preview=selection is not None)


def run(args, device):
    mem = {m: load_arrays(OUT / "calibration" / (m + ".npz")) for m in CFG["models"]}
    words = read(OUT / "instrument.json")["cues"]
    n = len(words)
    shared = (mem["qwen"]["a"] + mem["phi"]["a"]) / 2
    display_group = communities(shared, 8, "directed", 315)
    pos = layout(shared, display_group)
    folder = OUT / "networks"
    folder.mkdir(parents=True, exist_ok=True)
    write_rows(
        folder / "layout.csv",
        [
            dict(
                concept=w,
                x=float(pos[i, 0]),
                y=float(pos[i, 1]),
                display_community=int(display_group[i]),
            )
            for i, w in enumerate(words)
        ],
    )
    exports = []
    pictures = {}
    for m in CFG["models"]:
        ref = mem[m]
        fit = read(OUT / "calibration" / (m + ".json"))
        key = fit["choices"]["graph"]
        method, mode = key.split(".")
        fs, p, ok = load_cohort(m, "evaluation")
        sh = p[..., :n].reshape(len(fs), 2, 2, n, n)
        dif = sh[:, :, 0] - sh[:, :, 1]
        sd = sh[:, :, 0].sqrt() - sh[:, :, 1].sqrt()
        st = {(r["family"]): r for r in read_rows(OUT / "tables" / (m + "_structure.csv"))}
        table = {
            r["family"]: r
            for r in read_rows(OUT / "tables" / (m + "_primary.csv"))
            if r["method"] == key
        }
        margins = tensor([float(table[f["id"]]["margin"]) for f in fs])
        bdelta = block_mean(dif, ref["comm"])
        cc = cosine_rows(bdelta[:, 0], bdelta[:, 1])
        ec = cosine_rows(dif[:, 0], dif[:, 1])
        for field, values in (("community_cos", cc), ("edge_cos", ec)):
            archived = tensor([float(st[f["id"]][field]) for f in fs if f["id"] in st])
            assert torch.allclose(values[ok], archived, atol=1e-12, rtol=0)
        cases = selections(m, fs, margins, cc, ec, ok)
        neutral = ref["a"]
        groups = ref["comm"]
        role = roles(neutral, groups)
        top = no_self(neutral).topk(4, dim=1).indices
        visible = torch.zeros(n, n, device=GPU, dtype=torch.bool).scatter_(1, top, True)
        # Display mask is based on the neutral matrix and stays fixed through every historical panel.
        matrices = [
            ("neutral", neutral),
            ("w1_AB", sh[0, 0, 0]),
            ("w1_BA", sh[0, 0, 1]),
            ("w2_AB", sh[0, 1, 0]),
            ("w2_BA", sh[0, 1, 1]),
        ]
        ledgers = []
        for z, (name, mat) in enumerate(matrices):
            delta = torch.zeros_like(mat) if z == 0 else dif[0, (z - 1) // 2]
            for mask, tag in ((None, "full"), (visible, "preview")):
                exports.append(
                    export_graph(
                        folder,
                        m + "_" + name + "_" + tag,
                        mat,
                        words,
                        pos,
                        display_group,
                        role,
                        1 - mat.sum(1),
                        delta,
                        mask,
                        groups,
                    )
                )
            ix = torch.cartesian_prod(torch.arange(n, device=GPU), torch.arange(n, device=GPU))
            numbers = torch.stack((mat.flatten(), delta.flatten()), 1).tolist()
            ledgers.extend(
                dict(
                    condition=name,
                    source=words[i],
                    destination=words[j],
                    absolute=nu[0],
                    AB_minus_BA=nu[1],
                    self_loop=i == j,
                )
                for (i, j), nu in zip(ix.tolist(), numbers)
            )
        dump_gz(folder / (m + "_directed_edges.csv.gz"), ledgers)
        outside_words = read(OUT / "instrument.json")["words"][n:]
        outside_neutral = torch.stack(
            [load_arrays(OUT / "reference" / m / f"neutral_{j}.npz")["p"][:, n:] for j in range(4)]
        ).mean(0)
        outside_example = p[0, ..., n:].reshape(2, 2, n, len(outside_words))
        external_edges = []
        external_histories = [outside_neutral, *outside_example.flatten(0, 1)]
        for z, ((condition, _), law) in enumerate(zip(matrices, external_histories)):
            delta = (
                torch.zeros_like(law)
                if z == 0
                else outside_example[(z - 1) // 2, 0] - outside_example[(z - 1) // 2, 1]
            )
            values = torch.stack((law, delta), -1).tolist()
            for source, row in zip(words, values):
                external_edges.extend(
                    dict(
                        condition=condition,
                        source=source,
                        destination=target,
                        absolute=cell[0],
                        AB_minus_BA=cell[1],
                    )
                    for target, cell in zip(outside_words, row)
                )
        dump_gz(folder / (m + "_external_edges.csv.gz"), external_edges)
        picture_cases = []
        for case in cases:
            i = case["index"]
            f = fs[i]
            S, T = ref["parts"][0]
            sg, tg = gains(neutral, ref["parts"][:1], mode)
            op = ref["W_" + method][0]
            adjusted = sd[i, 0, S] / sg[0]
            per = fit["scales"][key] * op[:, :, None] * adjusted[None, :, :] * tg[0, :, None]
            pred = per.sum(1)
            actual = sd[i, 1, T]
            products = per * actual[:, None, :]
            largest = products.abs().flatten().argmax()
            ti, sj, k = torch.unravel_index(largest, products.shape)
            ii = int(T[ti])
            jj = int(S[sj])
            kk = int(k)
            triple = dict(
                target=words[ii],
                source=words[jj],
                response=words[kk],
                weight=float(op[ti, sj]),
                neutral_edge=float(neutral[ii, jj]),
                source_change=float(sd[i, 0, jj, kk]),
                target_change=float(actual[ti, k]),
                predicted=float(pred[ti, k]),
                product=float(products[ti, sj, k]),
                all_triples_score=float(products.sum() / pred.numel()),
            )
            assert abs(float((pred * actual).mean()) - triple["all_triples_score"]) < 1e-14
            trows = []
            displayed_paths = {}
            for label, v in (("agreement", (pred * actual)), ("reversal", -(pred * actual))):
                for rank, z in enumerate(v.flatten().topk(3).indices):
                    ti, k = torch.unravel_index(z, v.shape)
                    ii = int(T[ti])
                    kk = int(k)
                    if case["role"] == "prospective" and rank == 0:
                        sj = int(per[ti, :, k].abs().argmax())
                        jj = int(S[sj])
                        displayed_paths[label] = dict(
                            target=words[ii],
                            source=words[jj],
                            response=words[kk],
                            weight=float(op[ti, sj]),
                            neutral_edge=float(neutral[ii, jj]),
                            source_change=float(sd[i, 0, jj, kk]),
                            target_change=float(actual[ti, k]),
                            source_probabilities=sh[i, 0, :, jj, kk].tolist(),
                            target_probabilities=sh[i, 1, :, ii, kk].tolist(),
                            source_term=float(per[ti, sj, k]),
                            predicted=float(pred[ti, k]),
                        )
                    trows.append(
                        dict(
                            kind=label,
                            cue=words[ii],
                            response=words[kk],
                            predicted=float(pred[ti, k]),
                            actual=float(actual[ti, k]),
                            p=sh[i, :, :, ii, kk].flatten().tolist(),
                        )
                    )
            ego = {}
            for word in (
                "banana",
                "key",
                "memory",
                "river",
                "piano",
                "chef",
                words[int(role["participation"].argmax())],
            ):
                j = words.index(word)
                ix = (dif[i, :, j].abs().mean(0)).topk(4).indices
                ego[word] = [
                    dict(
                        response=words[k],
                        p=sh[i, :, :, j, k].flatten().tolist(),
                        delta=dif[i, :, j, k].tolist(),
                        signed=float(sd[i, 0, j, k] * sd[i, 1, j, k] / n),
                    )
                    for k in ix.tolist()
                ]
            leading = sh[i].argmax(-1)
            probe = words.index("key")
            probe_leaders = leading[..., probe].flatten()
            probe_values = sh[i, :, :, probe].reshape(4, n).gather(1, probe_leaders[:, None])
            stability = dict(
                same_leader_per_wording=(leading[:, 0] == leading[:, 1]).sum(-1).tolist(),
                cue=words[probe],
                leading_words=[words[j] for j in probe_leaders.tolist()],
                probabilities=probe_values.flatten().tolist(),
            )
            picture_cases.append(
                dict(
                    **case,
                    topics=f["topics"],
                    source_author=f["source"],
                    dialogue=[original(f, r) for r in (0, 1)],
                    orders={a: slots(f["index"], a) for a in ("AB", "BA")},
                    natural=bool(ok[i]),
                    margin=float(margins[i]),
                    edge_r=float(ec[i]),
                    community_r=float(cc[i]),
                    triple=triple,
                    predictions=trows,
                    displayed_paths=displayed_paths,
                    ego=ego,
                    named_leaders=stability,
                    square_residual=(1 - sh[i].sum(-1)).mean(-1).flatten().tolist(),
                    target_words=[words[k] for k in T.tolist()],
                    observed_words=[words[k] for k in S.tolist()],
                )
            )
        checkpoint(
            folder / (m + "_panels.npz"),
            neutral=neutral,
            external_neutral=outside_neutral,
            external_example=outside_example,
            example=sh[0],
            difference=dif[0],
            contribution=sd[0, 0] * sd[0, 1] / n,
            display_mask=visible,
            pos=pos,
            communities=groups,
            display_groups=display_group,
            community_delta=block_mean(dif[0], groups),
        )
        pictures[m] = picture_cases
    put(folder / "index.json", exports)
    put(folder / "cases.json", pictures)
    from .export_audit import run as verify_exports

    verify_exports([], device)
