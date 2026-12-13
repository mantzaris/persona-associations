"""Render the two final documents and check their pagination, text bounds, and primary numbers."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parents[1]
report = root / "report/phase2"
results = root / "results/ada_associations_v2"
qa = root / ".local/phase2/qa/final"
qa.mkdir(parents=True, exist_ok=True)
findings = json.loads((results / "findings.json").read_text())
receipts = {}
problems = []
for short, filename, generated, extra_pages, size in (
    ("report", "Phase_2_Experimental_Report", "experimental", 1, 1350),
    ("atlas", "Phase_2_Network_Atlas", "atlas", 0, 1800),
):
    doc = report / (filename + ".pdf")
    pages = qa / short
    pages.mkdir(exist_ok=True)
    expected = (report / "generated" / (generated + ".tex")).read_text().count(r"\section*{") + extra_pages
    bbox = subprocess.check_output(["pdftotext", "-bbox", str(doc), "-"])
    xml = ET.fromstring(bbox)
    text = subprocess.check_output(["pdftotext", "-layout", str(doc), "-"], text=True)
    (pages / "extracted.txt").write_text(text)
    subprocess.run(["pdftoppm", "-scale-to", str(size), "-png", str(doc), str(pages/"page")], check=True)
    texts = text.rstrip("\f\n").split("\f")
    geometry = []
    for i, page in enumerate(xml.findall(".//{*}page"), 1):
        words = page.findall(".//{*}word")
        width, height = (float(page.attrib[k]) for k in ("width", "height"))
        bad = [w.text for w in words if float(w.attrib["xMin"]) < -1 or float(w.attrib["yMin"]) < -1
               or float(w.attrib["xMax"]) > width + 1 or float(w.attrib["yMax"]) > height + 1]
        if bad or len(words) < 20:
            problems.append(f"{short} page {i} bounds/count: {bad[:7]} ({len(words)} words)")
        geometry.append(dict(page=i, words=len(words), width_pt=width, height_pt=height, out_of_bounds=bad))
    if len(geometry) != expected:
        problems.append(f"{short} has {len(geometry)} pages, planned {expected}")
    log = (report / "build" / (filename + ".log")).read_text(errors="replace")
    warnings = [line for line in log.splitlines() if re.search(r"Overfull|undefined references|Citation .* undefined",line)]
    if warnings:
        problems += [f"{short}: {line}" for line in warnings]
    if short == "report":
        front = " ".join(texts[0].replace("−", "-").split())
        for model in ("qwen", "phi"):
            d = findings["models"][model]["estimates"]["natural"]["D"]
            for k in ("mean", "lo", "hi"):
                val = f"{d[k]:.6f}"
                if val not in front:
                    problems.append(f"First-page {model} {k} missing: {val}")
    receipts[short] = dict(pdf=doc.name, sha256=hashlib.sha256(doc.read_bytes()).hexdigest(),
                           expected_pages=expected, pages=geometry, tex_warnings=warnings)
receipt = dict(documents=receipts, problems=problems)
(qa / "layout_audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
for short, data in receipts.items():
    print(short, len(data["pages"]), "pages", "expected", data["expected_pages"], flush=True)
for problem in problems:
    print(problem, flush=True)
if problems:
    raise SystemExit("Inspect the rendered pages and fix layout or numerical discrepancies.")
