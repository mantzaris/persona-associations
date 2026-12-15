"""Verify every published directed graph in native Gephi; render two common-coordinate reference plates."""

import gzip
import hashlib
import json
import math
import os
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
        subprocess.run(
            [
                "inkscape",
                str(svg),
                "--export-area-drawing",
                "--export-margin=5",
                "--export-filename=" + str(svg.with_suffix(".pdf")),
            ],
            env={**os.environ, "SOURCE_DATE_EPOCH": "1797206400"},
            check=True,
        )
    rows.append(entry)
(out / "native_imports.json").write_text(json.dumps(rows, indent=2) + "\n")
print("Verified native weighted directed imports", len(rows))
