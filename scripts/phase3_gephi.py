"""Verify native Gephi import, direction and attributes, then render the 32-concept network."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

root = Path(__file__).resolve().parents[1]
net = root / "results/ada_associations_v3/networks"
fig = root / "figures/phase3"
cache = root / ".local/phase3/gephi"
cache.mkdir(parents=True, exist_ok=True)
jar = Path(os.environ.get("GEPHI_TOOLKIT_JAR", root / ".local/phase2/gephi-toolkit-0.10.1-all.jar"))
digest = "3e4f5fd6c7d1d75c1e0bfbeae42cc58a1d22ae7c5d793a498e6c5842f22bf027"
assert hashlib.sha256(jar.read_bytes()).hexdigest() == digest


def vector_pdf(svg):
    subprocess.run(
        [
            "inkscape",
            str(svg),
            "--export-area-drawing",
            "--export-margin=5",
            "--export-filename=" + str(svg.with_suffix(".pdf")),
        ],
        check=True,
        env={**os.environ, "SOURCE_DATE_EPOCH": "1797120000"},
    )


checks = []
for row in json.loads((net / "expected_exports.json").read_text()):
    source = net / row["file"]
    if source.suffix == ".gz":
        scratch = cache / source.stem
        with gzip.open(source, "rb") as f, scratch.open("wb") as out:
            shutil.copyfileobj(f, out)
        source = scratch
    args = [
        "java",
        "-Xmx5g",
        "-Djava.awt.headless=true",
        "-Djava.util.prefs.userRoot=" + str(cache / "prefs"),
        "-cp",
        str(jar),
        str(root / "scripts/GephiAudit.java"),
        str(source),
        str(row["nodes"]),
        str(row["edges"]),
    ]
    if row["native_preview"]:
        args.append(str(cache / "phase3_preview"))
    subprocess.run(args, check=True, cwd=root)
    if row["native_preview"]:
        svg = fig / "gephi_native.svg"
        shutil.copyfile(cache / "phase3_preview.svg", svg)
        vector_pdf(svg)
    if row["file"] == "P12_320_display.gexf":
        svg = fig / "gephi_dense.svg"
        subprocess.run(
            [
                *args[:6],
                str(root / "scripts/Phase3GephiPreview.java"),
                str(source),
                str(svg),
                str(row["nodes"]),
            ],
            cwd=root,
            check=True,
        )
        vector_pdf(svg)
    checks.append(
        dict(
            file=row["file"],
            nodes=row["nodes"],
            edges=row["edges"],
            checked_directed=True,
            checked_signed_weight=True,
        )
    )
(net / "gephi_verified.json").write_text(
    json.dumps(dict(toolkit="0.10.1", sha256=digest, checks=checks), indent=2) + "\n"
)
