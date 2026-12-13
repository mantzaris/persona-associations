"""Round-trip the selected exports in Gephi and render the native C03 preview."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

root = Path(__file__).resolve().parents[1]
data = root / "results/ada_associations_v2"
net = data / "networks"
cache = root / ".local/phase2"
cache.mkdir(parents=True, exist_ok=True)
jar = Path(os.environ.get("GEPHI_TOOLKIT_JAR", cache / "gephi-toolkit-0.10.1-all.jar"))
expected = "3e4f5fd6c7d1d75c1e0bfbeae42cc58a1d22ae7c5d793a498e6c5842f22bf027"
if hashlib.sha256(jar.read_bytes()).hexdigest() != expected:
    raise RuntimeError("Gephi Toolkit distribution checksum differs")
parser = argparse.ArgumentParser()
parser.add_argument("--preview-only", action="store_true")
opts = parser.parse_args()
release_date = json.loads((data / "lock_receipt.json").read_text())["recorded_utc"][:10].encode()


def freeze_export_date(path):
    # NetworkX writes the machine's wall-clock date even when the data are identical.
    zipped = path.suffix == ".gz"
    opener = gzip.open if zipped else open
    field = rb'(<meta lastmodifieddate=")[^"]+(")'
    with opener(path, "rb") as stream:
        header = stream.read(1024)
        replacement, matches = re.subn(field, lambda m: m[1] + release_date + m[2], header)
        if matches != 1:
            raise ValueError(f"Missing GEXF release-date field in {path}")
        if replacement == header:
            return
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as raw:
            if zipped:
                with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out:
                    out.write(replacement)
                    shutil.copyfileobj(stream, out)
            else:
                raw.write(replacement)
                shutil.copyfileobj(stream, raw)
    tmp.replace(path)


checks = []
for name in (("C03",) if opts.preview_only else ("C03", "E08_32", "E08_64", "E08_128", "E08_256")):
    item = json.loads((net / (name + "_export.json")).read_text())
    for check in item["checks"]:
        preview = check["file"] == "C03_display.gexf"
        if opts.preview_only and not preview:
            continue
        path = net / check["file"]
        freeze_export_date(path)
        if path.suffix == ".gz":
            target = cache / path.stem
            with gzip.open(path, "rb") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            path = target
        args = ["java", "-Xmx6g", "-Djava.awt.headless=true",
                "-Djava.util.prefs.userRoot=" + str(cache / "gephi-prefs"), "-cp", str(jar),
                str(root / "scripts/GephiAudit.java"), str(path),
                str(check["nodes"]), str(check["directed_links"])]
        raw_preview = cache / "native_C03"
        if preview:
            args.append(str(raw_preview))
        subprocess.run(args, check=True, cwd=root)
        if preview:
            vector = root / "figures/phase2/gephi_C03.svg"
            shutil.copyfile(raw_preview.with_suffix(".svg"), vector)
            # Print the native Gephi SVG with a five-millimeter frame and stable PDF metadata.
            subprocess.run(["inkscape", str(vector), "--export-area-drawing", "--export-margin=5",
                            "--export-filename=" + str(vector.with_suffix(".pdf"))], check=True,
                           cwd=root, env={**os.environ, "SOURCE_DATE_EPOCH": "1797120000"})
        checks.append(dict(file=check["file"], nodes=check["nodes"], edges=check["directed_links"],
                           directed=True, sign_attribute=True))

if not opts.preview_only:
    (net / "gephi_toolkit_checks.json").write_text(
        json.dumps(dict(version="0.10.1", jar_sha256=expected, checks=checks), indent=2) + "\n")
