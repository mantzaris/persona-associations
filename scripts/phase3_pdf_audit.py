"""Render every page and check text bounds, key measured values and the presence of case material."""

import csv
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw

root = Path(__file__).resolve().parents[1]
report = root / "report/phase3"
out = root / "results/ada_associations_v3"
qa = root / ".local/phase3/qa"
qa.mkdir(parents=True, exist_ok=True)
findings = json.loads((out / "findings.json").read_text())
cases = json.loads((out / "atlas_cases.json").read_text())
receipt = {}
for short, docname in (("report", "Phase_3_Experimental_Report"), ("atlas", "Phase_3_Network_Atlas")):
    pdf = report / (docname + ".pdf")
    dest = qa / short
    dest.mkdir(exist_ok=True)
    # Each inspection uses fresh renders, including after a document loses a page.
    for pattern in ("page-*.png", "contact_*.jpg"):
        for previous_render in dest.glob(pattern):
            previous_render.unlink()
    subprocess.run(
        [
            "pdftoppm",
            "-scale-to",
            "1550" if short == "report" else "1850",
            "-png",
            str(pdf),
            str(dest / "page"),
        ],
        check=True,
    )
    layout = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True)
    (dest / "extracted.txt").write_text(layout)
    tree = ET.fromstring(subprocess.check_output(["pdftotext", "-bbox", str(pdf), "-"]))
    pages = []
    for i, p in enumerate(tree.findall(".//{*}page"), 1):
        words = p.findall(".//{*}word")
        width, height = [float(p.attrib[k]) for k in ("width", "height")]
        outside = [
            w.text
            for w in words
            if float(w.attrib["xMin"]) < -1
            or float(w.attrib["yMin"]) < -1
            or float(w.attrib["xMax"]) > width + 1
            or float(w.attrib["yMax"]) > height + 1
        ]
        if outside:
            raise ValueError((short, i, "outside", outside[:5]))
        if len(words) < 15:
            raise ValueError((short, i, "very little content", len(words)))
        pages.append(dict(page=i, words=len(words), width=width, height=height))
    texts = layout.split("\f")
    if short == "report":
        direction_page = next(t for t in texts if "Generalization to new topics" in t)
        for m in ("qwen", "phi", "nemo"):
            for dim in ("horizon", "beneficiary", "uncertainty"):
                v = findings[m]["primary"][dim]["accuracy"]["mean"]
                if v is not None:
                    label = {"qwen": "Qwen", "phi": "Phi", "nemo": "NeMo"}[m]
                    line = next(
                        line
                        for line in direction_page.splitlines()
                        if re.search(r"\b" + label + r"\s+" + dim + r"\b", line)
                    )
                    assert f"{v:.3f}" in line, (m, dim, line, v)
        memory_page = next(
            t for t in texts if "Memory for visible conversational history" in " ".join(t.split())
        )
        order_page = next(
            t
            for t in texts
            if "How much probability changes when only order changes?" in " ".join(t.split())
        )
        orders = json.loads((out / "order_effects.json").read_text())
        for model, label in (("qwen", "Qwen"), ("phi", "Phi")):
            for kind in ("ordinary", "perspective"):
                pattern = r"\b" + label + r"\s+" + kind + r"\b"
                line = next(line for line in memory_page.splitlines() if re.search(pattern, line))
                scalar = findings[model]["time"][kind]["schedule"]
                assert all(
                    f"{scalar[k]['mean']:.3f}" in line for k in ("last", "equal", "exponential")
                ), line
                line = next(line for line in order_page.splitlines() if re.search(pattern, line))
                check = orders[model]["contents"][kind]["direct_precision_case"]
                assert all(
                    f"{check[k]:.5f}" in line
                    for k in ("bf16_tv_lower", "fp32_tv_lower", "signed_delta_rms_error")
                ), line
    else:
        for j, case in enumerate(cases, 1):
            label = ("POST HOC CASE " if case["posthoc"] else "PROSPECTIVELY ASSIGNED CASE ") + str(j)
            pg = next(t for t in texts if re.search(re.escape(label) + r"\b", t.upper()))
            assert case["topic"].lower() in pg.lower(), case["topic"]
            for c in case["cells"]:
                for value in [f"{c['mass']:.4f}", *(f"{x:.5f}" for x in c["edges"])]:
                    assert value in pg, (j, value)
    if "undefined references" in (report / "build" / (docname + ".log")).read_text():
        raise ValueError("Unresolved references")
    renders = sorted(dest.glob("page-*.png"))
    assert len(renders) == len(pages)
    for start in range(0, len(renders), 4):
        thumb = (470, 590) if short == "report" else (690, 470)
        sheet = Image.new("RGB", (2 * (thumb[0] + 16), 2 * (thumb[1] + 32)), "#d8dcdd")
        draw = ImageDraw.Draw(sheet)
        for j, img in enumerate(renders[start : start + 4]):
            with Image.open(img) as source:
                p = ImageOps.contain(source.convert("RGB"), thumb)
                ox = (j % 2) * (thumb[0] + 16) + 8
                oy = (j // 2) * (thumb[1] + 32) + 15
                sheet.paste(p, (ox, oy))
                draw.text((ox, oy - 13), f"{short} {start + j + 1}", fill="#273d43")
        sheet.save(dest / f"contact_{start + 1:02}.jpg", quality=94)
    fonts = subprocess.check_output(["pdffonts", str(pdf)], text=True).splitlines()[2:]
    assert fonts and all(line.split()[-5] == "yes" for line in fonts)
    sources = []
    if short == "report":
        with (out / "reference_records.csv").open(newline="") as f:
            keys = {r["bib_key"] for r in csv.DictReader(f)}
        bibliography = (report / "references.bib").read_text()
        entries = re.split(r"(?m)^@\w+\{", bibliography)[1:]
        hrefs = {
            entry.split(",", 1)[0]: re.search(r"\\href\{([^}]+)\}", entry).group(1) for entry in entries
        }
        assert set(hrefs) == keys
        found = subprocess.check_output(["pdfinfo", "-url", str(pdf)], text=True)
        assert all(href in found for href in hrefs.values()), [
            key for key, href in hrefs.items() if href not in found
        ]
        sources = sorted(keys)
    receipt[short] = dict(
        embedded_font_objects=len(fonts),
        linked_primary_references=sources,
        file=pdf.name,
        sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        rendered=len(pages),
        pages=pages,
    )
(out / "pdf_audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
print({k: v["rendered"] for k, v in receipt.items()})
