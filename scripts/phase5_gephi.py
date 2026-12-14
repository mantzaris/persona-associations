"""Reimport all Phase 5 GEXF graphs and render the measured top-four neighborhoods."""

import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parents[1]
out = root / "results/ada_associations_v5/networks"
fig = root / "figures/phase5"
fig.mkdir(parents=True, exist_ok=True)
cache = root / ".local/phase5/gephi"
cache.mkdir(parents=True, exist_ok=True)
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
for row in json.loads((out / "exports.json").read_text()):
    path = out / row["file"]
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as src, (cache / path.stem).open("wb") as dst:
            shutil.copyfileobj(src, dst)
        path = cache / path.stem
    subprocess.run(
        [*java, str(root / "scripts/GephiAudit.java"), str(path), str(row["nodes"]), str(row["edges"])],
        check=True,
    )
    if row["native_preview"]:
        # Map measured weights to printable line widths in a rendering-only copy.
        # The native audit above and all published GEXFs use absolute probabilities.
        doc = ET.parse(path)
        namespace = "http://www.gexf.net/1.2draft"
        ET.register_namespace("", namespace)
        ET.register_namespace("viz", namespace + "/viz")
        edges = doc.findall(".//{*}edge")
        assert len(edges) == row["edges"]
        for edge in edges:
            probability = float(edge.attrib["weight"])
            assert 0 <= probability <= 1
            edge.set("weight", str(0.30 + 1.55 * math.sqrt(probability)))
        display = cache / ("print_" + path.name)
        doc.write(display, encoding="utf-8", xml_declaration=True)
        svg = fig / ("gephi_" + path.stem + ".svg")
        subprocess.run(
            [
                *java,
                str(root / "scripts/Phase4GephiPreview.java"),
                str(display),
                str(svg),
                str(row["nodes"]),
            ],
            check=True,
        )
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
