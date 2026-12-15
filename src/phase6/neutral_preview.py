"""Exercise native exports on independent neutral data before opening the evaluation."""

from .networks import *


def run(args, device):
    folder = CACHE / "neutral_preview"
    folder.mkdir(parents=True, exist_ok=True)
    words = read(OUT / "instrument.json")["cues"]
    n = len(words)
    a = {
        m: torch.stack(
            [load_arrays(OUT / "reference" / m / f"neutral_{j}.npz")["p"][:, :n] for j in range(4)]
        ).mean(0)
        for m in CFG["models"]
    }
    average = (a["qwen"] + a["phi"]) / 2
    common = communities(average, 8, "directed", 315)
    pos = layout(average, common)
    entries = []
    for m, net in a.items():
        groups = communities(net, 8, "directed", 315)
        role = roles(net, groups)
        top = no_self(net).topk(4, dim=1).indices
        visible = torch.zeros_like(net, dtype=torch.bool).scatter_(1, top, True)
        for name, mask in (("preview", visible), ("full", None)):
            entries.append(
                export_graph(
                    folder,
                    m + "_neutral_" + name,
                    net,
                    words,
                    pos,
                    common,
                    role,
                    1 - net.sum(1),
                    torch.zeros_like(net),
                    mask,
                    groups,
                )
            )
    put(folder / "index.json", entries)
