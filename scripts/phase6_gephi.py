"""Verify directed graphs in native Gephi and render every condition on one neutral page frame."""

import gzip
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parents[1]
out = root / "results/ada_associations_v6/networks"
cache = root / ".local/phase6/gephi"
cache.mkdir(parents=True, exist_ok=True)
fig = root / "figures/phase6"
if sys.argv[1:] == ["--neutral-development"]:
    out = root / ".local/phase6/neutral_preview"
    fig = out / "figures"
else:
    assert not sys.argv[1:]
fig.mkdir(parents=True, exist_ok=True)
jar = Path(os.environ.get("GEPHI_TOOLKIT_JAR", root / ".local/phase2/gephi-toolkit-0.10.1-all.jar"))
assert (
    hashlib.sha256(jar.read_bytes()).hexdigest()
    == "3e4f5fd6c7d1d75c1e0bfbeae42cc58a1d22ae7c5d793a498e6c5842f22bf027"
)
java = [
    "java",
    "-Xmx2g",
    "-Djava.awt.headless=true",
    "-Djava.util.prefs.userRoot=" + str(cache / "prefs"),
    "-cp",
    str(jar),
]
rows = []
exports = []
for graph in json.loads((out / "index.json").read_text()):
    src = out / graph["file"]
    doc = cache / src.stem
    with gzip.open(src, "rb") as zipped, doc.open("wb") as raw:
        shutil.copyfileobj(zipped, raw)
    check = subprocess.run(
        [
            *java,
            str(root / "scripts/Phase6GephiAudit.java"),
            str(doc),
            str(graph["nodes"]),
            str(graph["edges"]),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    entry = {**graph, "native_directed_import": True}
    if "_neutral_" in doc.stem or doc.stem.endswith("_full"):
        detail = doc.stem.split("_")[-1]
        xml = ET.parse(doc)
        ns = "http://www.gexf.net/1.2draft"
        ET.register_namespace("", ns)
        ET.register_namespace("viz", ns + "/viz")
        for e in xml.findall(".//{*}edge"):
            e.set(
                "weight",
                str(
                    (0.008 if detail == "full" else 0.22)
                    + 2.1 * math.sqrt(float(e.attrib["weight"]))
                ),
            )
        display = cache / ("print_" + doc.name)
        xml.write(display, encoding="utf-8", xml_declaration=True)
        svg = fig / (
            "gephi_" + doc.stem.split("_")[0] + ("_dense" if detail == "full" else "") + ".svg"
        )
        if "_neutral_" not in doc.stem:
            svg = fig / ("gephi_" + doc.stem.removesuffix("_full") + "_dense.svg")
        job = subprocess.run(
            [
                *java,
                str(root / "scripts/Phase6GephiPreview.java"),
                str(display),
                str(svg),
                str(graph["nodes"]),
                detail,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        entry["native_legend"] = job.stdout.strip().splitlines()[-1]
        native_frame = tuple(map(float, ET.parse(svg).getroot().attrib["viewBox"].split()))
        exports.append((svg, "_neutral_" in doc.stem, native_frame, entry))
    rows.append(entry)

# Gephi fits the canvas to its placed labels. Import geometry stays fixed, but
# independently cropped pages can give the same diagram slightly different printed scales.
reference = [bounds for _, neutral, bounds, _ in exports if neutral]
left = math.floor(min(x for x, y, w, h in reference)) - 24
top = math.floor(min(y for x, y, w, h in reference)) - 24
right = math.ceil(max(x + w for x, y, w, h in reference)) + 24
bottom = math.ceil(max(y + h for x, y, w, h in reference)) + 24
frame = [left, top, right - left, bottom - top]
for svg, _, (x, y, width, height), entry in exports:
    assert left <= x and top <= y and x + width <= right and y + height <= bottom, svg
    content = svg.read_text()
    header = re.search(r"<svg\b[^>]*>", content, flags=re.S)
    fixed = header.group()
    for field, value in (
        ("viewBox", " ".join(map(str, frame))),
        ("width", str(frame[2])),
        ("height", str(frame[3])),
    ):
        fixed, count = re.subn(r"\b" + field + r'="[^"]*"', field + '="' + value + '"', fixed)
        assert count == 1, (svg, field)
    svg.write_text(content[: header.start()] + fixed + content[header.end() :])
    entry["neutral_print_viewbox"] = frame
    subprocess.run(
        [
            "inkscape",
            str(svg),
            "--export-area-page",
            "--export-filename=" + str(svg.with_suffix(".pdf")),
        ],
        env={**os.environ, "SOURCE_DATE_EPOCH": "1797206400"},
        check=True,
    )
(out / "native_imports.json").write_text(json.dumps(rows, indent=2) + "\n")
print("Verified native weighted directed imports", len(rows))
