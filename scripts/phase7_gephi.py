"""Import every lossless Phase 7 graph in native Gephi and render comparable full-network panels."""

import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

ET.register_namespace("", "http://www.gexf.net/1.2draft")
ET.register_namespace("viz", "http://www.gexf.net/1.2draft/viz")

root = Path(__file__).resolve().parents[1]
out = root / "results/ada_associations_v7/networks"
fig = root / "figures/phase7"
cache = root / ".local/phase7/gephi"
fig.mkdir(parents=True, exist_ok=True)
cache.mkdir(parents=True, exist_ok=True)
jar = Path(
    os.environ.get(
        "GEPHI_TOOLKIT_JAR", root / ".local/phase2/gephi-toolkit-0.10.1-all.jar"
    )
)
assert (
    hashlib.sha256(jar.read_bytes()).hexdigest()
    == "3e4f5fd6c7d1d75c1e0bfbeae42cc58a1d22ae7c5d793a498e6c5842f22bf027"
)
env = {**os.environ, "SOURCE_DATE_EPOCH": "1797292800"}
java = [
    "java",
    "-Xmx2g",
    "-Djava.awt.headless=true",
    "-Djava.util.prefs.userRoot=" + str(cache / "prefs"),
    "-cp",
    str(jar),
]


def invoke(args):
    job = subprocess.run(list(map(str, args)), capture_output=True, text=True, env=env)
    if job.returncode:
        raise RuntimeError(job.stdout[-1600:] + "\n" + job.stderr[-3500:])
    return job.stdout.strip().splitlines()[-1] if job.stdout.strip() else ""


classes = cache / "classes"
classes.mkdir(exist_ok=True)
invoke([
    "java", "-m", "jdk.compiler/com.sun.tools.javac.Main", "-proc:none",
    "-cp", jar, "-d", classes, root / "scripts/Phase6GephiPreview.java",
    root / "scripts/Phase7GephiPreview.java", root / "scripts/Phase7GephiAudit.java",
])
java[-1] = os.pathsep.join((str(classes), str(jar)))


def verify_node_symbols(scientific, svg):
    """Compare every vector symbol to the registered layout and scientific role color."""
    expected = {}
    for node in scientific.findall(".//{*}node"):
        position = node.find("{*}position")
        color = node.find("{*}color")
        expected["id_" + node.get("id")] = (
            float(position.get("x")), -float(position.get("y")),
            "#" + "".join(f"{int(color.get(c)):02x}" for c in "rgb"),
        )
    symbols = ET.parse(svg).find(".//*[@id='nodes']")
    count = 0
    for symbol in symbols:
        x, y, color = expected.pop(symbol.get("class"))
        assert abs(float(symbol.get("cx")) - x) < 0.0002
        assert abs(float(symbol.get("cy")) - y) < 0.0002
        assert symbol.get("fill").lower() == color, symbol.get("class")
        count += 1
    assert not expected, "Native vector preview omitted a node"
    return count


def verify_strokes(scientific, svg, signed, factor):
    expected = {}
    for edge in scientific.findall(".//{*}edge"):
        key = ("id_" + edge.get("source"), "id_" + edge.get("target"))
        color = None
        if signed:
            rgb = edge.find("{*}color")
            color = "#" + "".join(f"{int(rgb.get(channel)):02x}" for channel in "rgb")
        expected[key] = (factor * float(edge.get("weight")), color)
    paths = ET.parse(svg).find(".//*[@id='edges']")
    count = 0
    for path in paths:
        ids = path.get("class").split()
        width, color = expected.pop((ids[0], ids[-1]))
        assert math.isclose(float(path.get("stroke-width")), width, rel_tol=1e-6, abs_tol=1e-8)
        if signed:
            assert path.get("stroke").lower() == color
        count += 1
    assert not expected, "Native vector preview omitted a directed edge"
    return count


def role_palette(scientific, side):
    colors = {}
    for node in scientific.findall(".//{*}node"):
        role = int(node.find(".//{*}attvalue[@for='" + side + "_role']").get("value"))
        rgb = node.find("{*}color")
        value = "#" + "".join(f"{int(rgb.get(c)):02x}" for c in "rgb")
        assert colors.setdefault(role, value) == value
    assert sorted(colors) == list(range(8))
    return [colors[i] for i in range(8)]


def print_key(entry, x, y):
    stem = entry["file"].removesuffix(".gexf.gz")
    model, name = stem.split("_", 1)
    titles = {
        "neutral": "Neutral reference",
        "neutral_backbone": "Three strongest neutral destinations per cue",
        "neutral_incoming_roles": "Neutral reference with response roles",
        "w1_AB": "U004  ·  wording 1  ·  topic order AB",
        "w1_BA": "U004  ·  wording 1  ·  topic order BA",
        "signed_backbone": "U004  ·  signed agreement on the neutral display edges",
        "reproducible": "U004  ·  signed agreement across the two rewrites",
        "historical_N133": "N133  ·  historical signed change",
    }
    title = {"qwen": "Qwen", "phi": "Phi"}[model] + "   /   " + titles[name]
    signed = entry["weight"] == "absolute signed magnitude"
    parts = [f'<g id="scientific-key" transform="translate({x} {y})" font-family="DejaVu Sans, sans-serif" fill="#223b46">']

    def label(xp, yp, content, size=23, weight="normal"):
        parts.append(f'<text x="{xp}" y="{yp}" font-size="{size}" font-weight="{weight}">{escape(content)}</text>')

    label(0, 24, title, 28, "bold")
    label(0, 65, "Cue roles" if entry["color_side"] == "source" else "Response roles")
    for i, color in enumerate(entry["role_color_key"]):
        xp = 197 + i * 68
        parts.append(f'<circle cx="{xp}" cy="57" r="9" fill="{color}"/>')
        label(xp + 14, 65, str(i + 1))
    label(815, 65, "Arrow direction   cue → response")
    label(0, 106, "Width  ·  |change|" if signed else "Width  ·  probability")
    factor = 2.0 if entry["edges"] >= 1024 else 2.55
    for i, value in enumerate((0.01, 0.1, 0.5)):
        xp = 263 + i * 158
        width = factor * (0.004 + (6.0 if signed else 2.2) * math.sqrt(value))
        parts.append(f'<line x1="{xp}" x2="{xp + 48}" y1="98" y2="98" stroke="#344e57" stroke-width="{width:.6f}"/>')
        label(xp + 58, 106, f"{value:.2f}")
    if signed:
        for i, (color, text) in enumerate((("#237593","Gain"),("#b8543d","Loss"),("#b9c4c5","Zero"))):
            xp = 824 + 158 * i
            parts.append(f'<rect x="{xp}" y="91" width="19" height="12" fill="{color}"/>')
            label(xp + 28, 106, text)
    parts.append("</g>")
    return "\n".join(parts)


entries = []
exports = []
for r in json.loads((out / "index.json").read_text()):
    original = out / r["file"]
    raw = cache / original.stem
    with gzip.open(original, "rb") as x, raw.open("wb") as y:
        shutil.copyfileobj(x, y)
    msg = invoke(
        [
            *java,
            "Phase7GephiAudit",
            raw,
            r["nodes"],
            r["edges"],
            r["self_loops"],
        ]
    )
    entry = {**r, "native_readback": msg}
    entries.append(entry)
    if not r["native_preview"]:
        continue
    tree = ET.parse(raw)
    is_signed = r["weight"] == "absolute signed magnitude"
    for e in tree.findall(".//{*}edge"):
        # Fixed display-only transformations leave released scientific GEXF weights intact.
        w = float(e.attrib["weight"])
        e.set("weight", str(0.004 + (6.0 if is_signed else 2.2) * math.sqrt(w)))
    doc = cache / ("preview_" + raw.name)
    tree.write(doc, encoding="utf-8", xml_declaration=True)
    svg = fig / ("gephi_" + raw.stem + ".svg")
    note = invoke(
        [
            *java,
            "Phase7GephiPreview",
            doc,
            svg,
            r["nodes"],
            "full" if r["edges"] >= 1024 else "preview",
            "signed" if is_signed else "absolute",
        ]
    )
    entry["role_color_key"] = role_palette(tree, r["color_side"])
    entry["native_preview_summary"] = note
    entry["verified_native_node_positions_and_colors"] = verify_node_symbols(tree, svg)
    factor = 2.0 if r["edges"] >= 1024 else 2.55
    count = verify_strokes(tree, svg, is_signed, factor)
    entry["verified_native_stroke_widths"] = count
    if is_signed:
        entry["verified_native_sign_colors"] = count
    bounds = list(map(float, ET.parse(svg).getroot().attrib["viewBox"].split()))
    exports.append((svg, bounds, entry))
left = math.floor(min(x for _, (x, y, w, h), _ in exports)) - 12
top = math.floor(min(y for _, (x, y, w, h), _ in exports)) - 12
right = math.ceil(max(x + w for _, (x, y, w, h), _ in exports)) + 12
bottom = math.ceil(max(y + h for _, (x, y, w, h), _ in exports)) + 12
frame = [left, top, right - left, bottom - top + 134]
for svg, _, entry in exports:
    s = svg.read_text()
    header = re.search(r"<svg\b[^>]*>", s, re.S)
    head = header.group()
    for k, v in (
        ("viewBox", " ".join(map(str, frame))),
        ("width", str(frame[2])),
        ("height", str(frame[3])),
    ):
        head, n = re.subn(r"\b" + k + r'="[^"]*"', k + '="' + v + '"', head)
        assert n == 1
    framed = s[: header.start()] + head + s[header.end() :]
    assert framed.count("</svg>") == 1
    framed = framed.replace("</svg>", print_key(entry, left + 28, bottom + 6) + "\n</svg>")
    svg.write_text("\n".join(line.rstrip(" \t") for line in framed.splitlines()) + "\n")
    invoke(
        [
            "inkscape",
            svg,
            "--export-area-page",
            "--export-filename=" + str(svg.with_suffix(".pdf")),
        ]
    )
    entry["common_print_frame"] = frame
(out / "native_imports.json").write_text(json.dumps(entries, indent=2) + "\n")
print(
    "Verified",
    len(entries),
    "native directed graphs and",
    len(exports),
    "vector previews",
)
