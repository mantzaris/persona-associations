"""Native directed-graph reimport and fixed-scale rendering; requires the pinned Gephi Toolkit."""

import gzip, hashlib, json, os, shutil, subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / "results/ada_associations_v4/networks"
fig = root / "figures/phase4"
cache = root / ".local/phase4/gephi"
cache.mkdir(exist_ok=True, parents=True)
jar = Path(os.environ.get("GEPHI_TOOLKIT_JAR", root / ".local/phase2/gephi-toolkit-0.10.1-all.jar"))
sha = "3e4f5fd6c7d1d75c1e0bfbeae42cc58a1d22ae7c5d793a498e6c5842f22bf027"
assert hashlib.sha256(jar.read_bytes()).hexdigest() == sha
prefix = [
    "java",
    "-Xmx3g",
    "-Djava.awt.headless=true",
    "-Djava.util.prefs.userRoot=" + str(cache / "prefs"),
    "-cp",
    str(jar),
]
checks = []
for row in json.loads((out / "exports.json").read_text()):
    p = out / row["file"]
    if p.suffix == ".gz":
        target = cache / p.stem
        with gzip.open(p, "rb") as src, target.open("wb") as dest:
            shutil.copyfileobj(src, dest)
        p = target
    subprocess.run(
        [*prefix, str(root / "scripts/GephiAudit.java"), str(p), str(row["nodes"]), str(row["edges"])],
        check=True,
    )
    if row["native_preview"]:
        svg = fig / ("gephi_" + p.stem + ".svg")
        subprocess.run(
            [
                *prefix,
                str(root / "scripts/Phase4GephiPreview.java"),
                str(p),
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
            check=True,
            env={**os.environ, "SOURCE_DATE_EPOCH": "1797206400"},
        )
    checks.append(
        dict(
            file=row["file"],
            nodes=row["nodes"],
            edges=row["edges"],
            directed=True,
            signed_change_present=True,
            native_svg=row["native_preview"],
        )
    )
(out / "gephi_verified.json").write_text(
    json.dumps(dict(toolkit="0.10.1", sha256=sha, graphs=checks), indent=2) + "\n"
)
