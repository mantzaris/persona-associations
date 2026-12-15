"""Read plotted SVG coordinates against the visible ticks and released family estimates."""

import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET


def check_axis(axis, quantities, labels):
    groups = {g.get("id"): g for g in axis.iter() if g.get("id")}
    ticks = []
    rows = {}
    for key, group in groups.items():
        if key.startswith("xtick_"):
            label = group.find(".//{*}text")
            value = float("".join(label.itertext()).replace("−", "-"))
            ticks.append((value, float(label.get("x"))))
        if key.startswith("ytick_"):
            marker = group.find(".//{*}use")
            rows[float(marker.get("y"))] = "".join(group.find(".//{*}text").itertext())
    ticks.sort()
    (left, xleft), (right, xright) = ticks[0], ticks[-1]
    assert right > left and xright > xleft

    def position(v):
        return xleft + (v - left) * (xright - xleft) / (right - left)

    errors = [abs(x - position(value)) for value, x in ticks]
    row_positions = []
    for prefix, estimate in quantities.items():
        if prefix + "-point" not in groups:
            continue
        point = groups[prefix + "-point"].find(".//{*}use")
        line = groups[prefix + "-interval"].find(".//{*}path")
        endpoints = re.findall(r"[ML]\s*([-+.\deE]+)\s+([-+.\deE]+)", line.get("d"))
        assert len(endpoints) == 2, prefix
        observed = [float(point.get("x")), float(endpoints[0][0]), float(endpoints[1][0])]
        for x, name in zip(observed, ("mean", "lo", "hi")):
            errors.append(abs(x - position(100 * estimate[name])))
        y = float(point.get("y"))
        errors.extend(abs(float(ey) - y) for _, ey in endpoints)
        tick = min(rows, key=lambda pos: abs(y - pos))
        errors.append(abs(y - tick))
        if prefix in labels:
            assert rows[tick] == labels[prefix], (prefix, rows[tick])
        row_positions.append(y)
    assert len(row_positions) == len(set(row_positions)) == len(rows)
    assert max(errors) < 0.00005, max(errors)
    return dict(
        series=len(rows),
        mean_and_interval_coordinates=3 * len(rows),
        maximum_vector_error_points=max(errors),
    )


def verify(root, primary):
    folder = root / "figures/phase6"
    checked = {}
    for name, axis_ids in (("competing_methods", (1, 2)), ("family_distributions", (3, 4))):
        svg = ET.parse(folder / (name + ".svg"))
        figures = {}
        for m, number in zip(("qwen", "phi"), axis_ids):
            v = primary[m]
            axis = svg.find(f".//*[@id='axes_{number}']")
            assert axis is not None
            if name == "competing_methods":
                quantities = {
                    f"accuracy-{m}-{k}": row["accuracy"] for k, row in v["methods"].items()
                }
                registered_labels = {
                    "qwen": (
                        "Harmonic interpolation (scaled)",
                        "Mean cue change (scaled)",
                        "Strength null · Reverse one hop (scaled)",
                    ),
                    "phi": (
                        "Directed graph-prior ridge",
                        "Cross-wording ridge",
                        "Strength null · Directed graph-prior ridge",
                    ),
                }
                labels = {
                    f"accuracy-{m}-{v['choices'][role]}": label
                    for role, label in zip(("graph", "baseline", "null"), registered_labels[m])
                }
                for role, k in v["choices"].items():
                    assert axis.find(f".//*[@id='accuracy-{m}-{k}-point']") is not None
                    assert all(
                        abs(v["methods"][k]["accuracy"][s] - v["populations"]["natural"][role][s])
                        < 1e-12
                        for s in ("mean", "lo", "hi")
                    )
            else:
                quantities = {
                    f"gain-{m}-{k}": v["populations"]["natural"][k]
                    for k in ("baseline_gain", "null_gain")
                }
                labels = {
                    f"gain-{m}-baseline_gain": "Graph − non-network",
                    f"gain-{m}-null_gain": "Graph − strength null",
                }
            figures[m] = check_axis(axis, quantities, labels)
        checked[name] = figures
    return checked


def verify_case_plate(path, case):
    """Check each printed arrow against its word labels and measured change in percentage points."""
    svg = ET.parse(path)
    count = 0
    for w in (1, 2):
        for j, edge in enumerate(case["predictions"], 1):
            paths = svg.findall(f".//*[@id='wording-{w}-edge-{j}']/{{*}}path")
            assert len(paths) == 2, (path, w, j)
            line, head = paths
            style = dict(item.strip().split(": ", 1) for item in line.get("style").split(";"))
            ab, ba = edge["p"][2 * (w - 1) : 2 * w]
            pp = 100 * (ab - ba)
            color = "#9aa9ac" if abs(pp) < 0.01 else ("#007a71" if pp > 0 else "#bd552d")
            assert style["stroke"] == color and "fill: " + color in head.get("style")
            assert ("stroke-dasharray" in style) == (abs(pp) < 0.01)
            assert abs(float(style.get("stroke-width", 1)) - (0.45 + 1.1 * abs(pp) ** 0.5)) < 1e-5
            points = [
                float(v)
                for v in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", line.get("d"))
            ]
            assert len(points) == 6 and points[0] < points[-2], (path, w, j)
            for role, label, y in (
                ("cue", edge["cue"], points[1]),
                ("response", edge["response"], points[-1]),
            ):
                text = svg.find(f".//*[@id='wording-{w}-{role}-{label}']/{{*}}text")
                assert text is not None and "".join(text.itertext()) == label
                assert abs(float(text.get("y")) - y) < 7, (path, w, j, label)
            count += 1
    return count


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    primary = json.loads((root / "results/ada_associations_v6/primary.json").read_text())
    print(json.dumps(verify(root, primary), indent=2))
