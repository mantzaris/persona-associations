"""Outcome-independent lexical and development-network characterization of the cue pool."""

import re
import zipfile
from transformers import AutoTokenizer
from .design import CFG
from .common import *


def betweenness(adj):
    n = len(adj)
    identity = torch.eye(n, device=GPU, dtype=torch.double)
    count = identity.clone()
    front = identity.clone()
    distance = torch.full_like(count, n + 1)
    distance.fill_diagonal_(0)
    for d in range(1, n):
        front = (front @ adj).masked_fill(count > 0, 0)
        if not front.any():
            break
        count += front
        distance[front > 0] = d
    vals = []
    for k in range(n):
        through = distance[:, k, None] + distance[k, None, :] == distance
        through[k, :] = False
        through[:, k] = False
        vals.append(
            (
                (count[:, k, None] * count[k, None, :] / count.clamp_min(1)) * through
            ).sum()
        )
    return torch.stack(vals) / ((n - 1) * (n - 2))


def run(args, device):
    names = CFG["pool"]
    ix = {c: j for j, c in enumerate(names)}
    n = len(ix)
    wordnet = CACHE / "wordnet.zip"
    assert (
        file_hash(wordnet)
        == "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"
    )
    sense = torch.zeros(n, 4, device=GPU, dtype=torch.double)
    with zipfile.ZipFile(wordnet) as arc:
        for p, pos in enumerate(("noun", "verb", "adj", "adv")):
            rec = [
                s.decode("ascii").split()
                for s in arc.open("wordnet/index." + pos)
                if not s.startswith(b" ")
            ]
            for row in rec:
                if row[0] in ix:
                    sense[ix[row[0]], p] = int(row[2])
    sources = ORIGINAL["source_hashes"]
    tokens = []
    for fname, hsh in sources.items():
        path = ROOT / ".local/phase4/public_domain" / (fname + ".txt")
        assert file_hash(path) == hsh
        tokens.extend(
            ix.get(w, n) for w in re.findall(r"[a-z]+", path.read_text().lower())
        )
    counts = torch.bincount(tensor(tokens, torch.long), minlength=n + 1).double()
    freq = counts[:n] / counts.sum() * 1e6
    menu = read(OUT / "battery/menus.json")
    selection = read(OUT / "battery/selection.json")
    models = {}
    for m in ("qwen", "phi"):
        ps = torch.stack(
            [load_arrays(OUT / f"pool/{m}/P{i:03}.npz")["p"] for i in range(8)]
        )
        base = ps.mean((0, 1))
        graph = torch.zeros(n, n, device=GPU, dtype=torch.double)
        for j, c in enumerate(names):
            for k, w in enumerate(menu[c]):
                if w in ix:
                    graph[j, ix[w]] = base[j, k]
        graph.fill_diagonal_(0)
        bt = betweenness((graph > 0.01).double())
        from phase4.graphs import layout

        xy, com = layout(graph)
        total = graph.sum(1)
        shares = torch.zeros(n, 6, device=GPU, dtype=torch.double).scatter_add_(
            1, com.expand(n, -1), graph
        ) / total[:, None].clamp_min(1e-20)
        part = torch.where(total > 0, 1 - shares.square().sum(1), 0.0)
        tokenizer = AutoTokenizer.from_pretrained(
            ROOT / ".local/models" / ORIGINAL["models"][m][0], local_files_only=True
        )
        entry = selection["development"][m]
        entropy = tensor(entry["entropy"])
        props = dict(
            entropy=entropy,
            plausible_named=(base >= 0.01).sum(-1),
            menu_size=tensor([len(menu[c]) for c in names]),
            effective_response_count=entropy.exp(),
            captured=base.sum(-1),
            degree=graph.sum(0) + total,
            betweenness=bt,
            participation=part,
            wordnet_senses=sense.sum(1),
            book_frequency_million=freq,
            tokenization=tensor(
                [len(tokenizer.encode(c, add_special_tokens=False)) for c in names]
            ),
            development_contribution=tensor(entry["signed"]),
            stability=ps.std((0, 1)).mean(-1),
            abstract=tensor(
                [
                    float(
                        c
                        in (
                            CFG["cue_categories"]["abstract"]
                            + " "
                            + CFG["cue_categories"]["emotion"]
                        ).split()
                    )
                    for c in names
                ]
            ),
        )
        models[m] = {k: v.tolist() for k, v in props.items()}
    put(
        OUT / "battery/properties.json",
        dict(
            names=names,
            models=models,
            wordnet_sha256=file_hash(wordnet),
            literary_text_hashes=sources,
            definition="development graphs retain only named targets also in the candidate pool; directed geodesic betweenness threshold .01; frequency is a four-book proxy",
            device=device,
        ),
    )
