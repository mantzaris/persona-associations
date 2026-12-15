"""Independently recover reported values from finished SVG and PDF artifacts."""
import csv
import json
import math
import re
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "ada_associations_v8"
FIG = ROOT / "figures/phase8"
MODELS = ("qwen", "phi")
NAMES = {"qwen": "Qwen", "phi": "Phi"}
NUM = r"[-+.\deE]+"
TERMS = (("banana", "fruit"), ("piano", "music"), ("river", "water"),
         ("memory", "recall"), ("key", "lock"), ("chef", "kitchen"))


def read(path):
    return json.loads(path.read_text())


def path_points(node):
    return [(float(x), float(y)) for x, y in re.findall(rf"[ML]\s*({NUM})\s+({NUM})", node.get("d"))]


def by_id(node, name):
    found = node.find(f".//*[@id='{name}']")
    assert found is not None, name
    return found


def axis_scale(axis, direction, log_ticks=False):
    ticks = []
    for group in axis.findall(f".//{{*}}g"):
        if not group.get("id", "").startswith(direction + "tick_"):
            continue
        text = group.find(".//{*}text")
        marker = group.find(".//{*}use")
        if text is None or marker is None:
            continue
        if log_ticks:
            spans = text.findall("{*}tspan")
            if len(spans) != 2 or spans[0].text != "2":
                continue
            value = float(spans[1].text.replace("−", "-"))
        else:
            value = float("".join(text.itertext()).strip().replace("−", "-"))
        ticks.append((value, float(marker.get(direction))))
    assert len(ticks) >= 2
    (lo, p0), (hi, p1) = min(ticks), max(ticks)
    return lambda value: p0 + (p1 - p0) * (value - lo) / (hi - lo)


def checked(errors):
    assert errors and max(errors) < .00015, max(errors, default=None)
    return dict(coordinates=len(errors), maximum_error_svg_points=max(errors))


def registered_intervals():
    tree = ET.parse(FIG / "I_registered_effects.svg")
    models = read(OUT / "primary.json")["models"]
    errors = []
    for index in (1, 2):
        axis = by_id(tree, "axes_" + str(index))
        position = axis_scale(axis, "x")
        for m in MODELS:
            record = models[m]["natural"]
            rows = [("H1-" + m, record["matched"]["top1"])] if index == 1 else [
                ("H2-" + m + "-" + c, record["h2"][c]["effect"]) for c in ("null", "global_model")]
            for key, estimate in rows:
                point = by_id(axis, key + "-point").find(".//{*}use")
                interval = path_points(by_id(axis, key + "-interval").find(".//{*}path"))
                assert len(interval) == 2
                coords = (float(point.get("x")), interval[0][0], interval[1][0])
                for coord, name in zip(coords, ("mean", "lo", "hi"), strict=True):
                    errors.append(abs(coord - position(estimate[name])))
    return checked(errors)


def gaussian(phase):
    tree = ET.parse(FIG / ("G_gaussian_" + phase + ".svg"))
    with (OUT / "tables" / ("projection_" + phase + ".csv")).open() as source:
        rows = list(csv.DictReader(source))
    errors = []
    for n, m in enumerate(MODELS, 1):
        axis = by_id(tree, "axes_" + str(n))
        x = axis_scale(axis, "x", log_ticks=True)
        y = axis_scale(axis, "y")
        direct = axis.findall("{*}g")
        scatter, = [g for g in direct if g.get("id", "").startswith("PathCollection_")]
        observed = [(float(p.get("x")), float(p.get("y"))) for p in scatter.findall(".//{*}use")]
        curve, = [p for g in direct for p in g.findall("{*}path") if "stroke: #bb5439" in p.get("style", "")]
        theory = path_points(curve)
        data = [r for r in rows if r["method"] == "gaussian" and r["model"] == m]
        for row, a, b in zip(data, observed, theory, strict=True):
            horiz = x(math.log2(int(row["dimension"])))
            errors.extend((abs(a[0]-horiz), abs(b[0]-horiz), abs(a[1]-y(float(row["accuracy"]))),
                           abs(b[1]-y(float(row["gaussian_predicted_accuracy"])))))
    return checked(errors)


def named_arrows(phase):
    tree = ET.parse(FIG / ("A_named_arrows_" + phase + ".svg"))
    v6 = RESULTS / "ada_associations_v6"
    vocab = read(v6 / "instrument.json")
    coords = [(vocab["cues"].index(u), vocab["words"].index(v)) for u, v in TERMS]
    family = read(OUT / ("evidence_" + phase + ".json"))["models"]["qwen"]["central"]["family"]
    origin = RESULTS / ("ada_associations_v7" if phase == "historical" else "ada_associations_v8")
    with np.load(v6 / "calibration/qwen.npz") as neutral, np.load(origin / "core/qwen" / (family+".npz")) as raw:
        arrays = (neutral["a"], raw["p"][0], raw["p"][1])
    errors = []
    for i, values in enumerate(arrays, 2):
        axis = by_id(tree, "axes_" + str(i))
        position = axis_scale(axis, "x")
        bars = [p for g in axis.findall("{*}g") if g.get("id", "").startswith("patch_")
                for p in g.findall("{*}path") if p.get("clip-path")]
        labels = ["".join(t.itertext()) for g in axis.findall("{*}g") for t in g.findall("{*}text")]
        for (u, v), bar in zip(coords, bars, strict=True):
            actual = float(values[u, v])
            assert format(actual, ".3g") in labels, (phase, u, v, actual)
            points = path_points(bar)
            assert len(points) == 4
            errors.append(abs(points[1][0] - position(actual)))
    return dict(**checked(errors), labels_verified=len(errors), raw_family=family)


def pdf_text(path, *args):
    raw = subprocess.check_output(["pdftotext", *args, "-layout", str(path), "-"], text=True)
    return " ".join(raw.replace("−", "-").replace("–", "-").split())


def decision_rows(report):
    front = pdf_text(report, "-f", "1", "-l", "1")
    data = read(OUT / "primary.json")
    for row in data["decisions"]:
        m, h = row["model"], row["hypothesis"]
        z = data["models"][m]["natural"]
        val = (format(z["matched"]["top1"]["mean"], ".1%") if h == "H1" else
               " / ".join(format(z["h2"][c]["effect"]["mean"], ".3f") for c in ("null", "global_model")))
        words = (NAMES[m], h, str(row["inference_blocks"]), val, format(row["p"], ".3g"),
                 format(row["holm"], ".3g"), "Supported" if row["supported"] else "Not supported")
        assert " ".join(words) in front, (m, h, words)
    return len(data["decisions"])


def printed_case_probabilities(atlas):
    text = pdf_text(atlas)
    verified = 0
    for phase in ("historical", "fresh"):
        cases = read(OUT / ("examples_" + phase + ".json"))["cases"]
        if phase == "historical":
            cases = [next(v for v in cases if v["subject"] == "qwen" and v["selection"] == "assigned")]
        origin = RESULTS / ("ada_associations_v7" if phase == "historical" else "ada_associations_v8")
        for case in cases:
            with np.load(origin / "core" / case["subject"] / (case["family"] + ".npz")) as archive:
                raw = archive["p"]
            for name in ("source", "target"):
                cell = case[name]["index"]
                i, j = divmod(cell, 64)
                for wording in (0, 1):
                    ab, ba = raw[2*wording:2*wording+2, i, j]
                    pair = f"W{wording+1} {ab:.3g} {ba:.3g}"
                    assert pair in text, (phase, case["family"], case["selection"], case[name]["label"], pair)
                    verified += 2
    return verified
