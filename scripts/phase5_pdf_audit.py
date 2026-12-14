"""Render both Phase 5 documents, check printed numbers and prepare full-page inspection sheets."""

import csv
import gzip
import hashlib
import json
import re
import subprocess
from pathlib import Path
from xml.etree import ElementTree

from PIL import Image, ImageDraw, ImageOps

root = Path(__file__).resolve().parents[1]
doc = root / "report/phase5"
out = root / "results/ada_associations_v5"
primary = json.loads((out / "primary.json").read_text())


def check_fixed_ledgers(extracted, document):
    pages = extracted.replace("−", "-").split("\f")
    specs = (
        ("qwen", "F31", "river", "flow"),
        ("phi", "F27", "memory", "recall"),
        ("qwen", "P016", "key", None),
        ("phi", "P017", "memory", None),
    )
    for model, family, cue, required in specs:
        old = family.startswith("F")
        source = out / ("discovery" if old else "tables") / "edges.csv.gz"
        fields = ("p_AB1", "p_BA1", "p_AB2", "p_BA2") if old else ("AB1", "BA1", "AB2", "BA2")
        with gzip.open(source, "rt") as stream:
            rows = [
                row for row in csv.DictReader(stream)
                if (row["model"], row["family"], row["cue"]) == (model, family, cue)
            ]
        page = next(
            p for p in pages if family in p and any(
                cue + " / other" in " ".join(line.split()) for line in p.splitlines()
            )
            and ("exchanges behind " + family in p if document == "atlas" else True)
            and any(f"{float(r['contribution']):.7f}" in p for r in rows if r["response"] == "<other>")
        )
        verified = set()
        for row in rows:
            name = row["response"]
            display = cue + " / " + ("other" if name == "<other>" else name)
            numbers = [f"{100 * float(row[k]):.1f}%" for k in fields]
            numbers.append(f"{float(row['contribution']):.7f}")
            if any(
                display in " ".join(line.split()) and all(x in line for x in numbers)
                for line in page.splitlines()
            ):
                verified.add(name)
        assert "<other>" in verified and len(verified) >= 2, (document, family, verified)
        assert required is None or required in verified, (document, family, required)
    return len(specs)


audit = {}
for key, stem in (
    ("report", "Phase_5_Experimental_Report"),
    ("atlas", "Phase_5_Network_Atlas"),
):
    pdf = doc / (stem + ".pdf")
    target = root / ".local/phase5/qa" / key
    target.mkdir(parents=True, exist_ok=True)
    for pattern in ("page-*.png", "contact-*.jpg"):
        for stale in target.glob(pattern):
            stale.unlink()
    subprocess.run(
        [
            "pdftoppm",
            "-scale-to",
            "1600" if key == "report" else "1850",
            "-png",
            pdf,
            target / "page",
        ],
        check=True,
    )
    bbox = ElementTree.fromstring(
        subprocess.check_output(["pdftotext", "-bbox", pdf, "-"])
    )
    pages = []
    for i, page in enumerate(bbox.findall(".//{*}page"), 1):
        width, height = [float(page.attrib[k]) for k in ("width", "height")]
        words = page.findall(".//{*}word")
        assert len(words) > 15, (key, i, len(words))
        for word in words:
            x, y, X, Y = [
                float(word.attrib[k]) for k in ("xMin", "yMin", "xMax", "yMax")
            ]
            assert x >= -1 and y >= -1 and X <= width + 1 and Y <= height + 1, (
                key,
                i,
                word.text,
            )
        pages.append(dict(page=i, words=len(words), paper_pt=[width, height]))
    fonts = subprocess.check_output(["pdffonts", pdf], text=True).splitlines()[2:]
    assert fonts and all(r.split()[-5] == "yes" for r in fonts), fonts
    extracted = subprocess.check_output(["pdftotext", "-layout", pdf, "-"], text=True)
    (target / "extracted.txt").write_text(extracted)
    log = (doc / "build" / (stem + ".log")).read_text()
    assert not re.search(r"undefined references|(?:Citation|Reference).*undefined", log)
    images = sorted(
        target.glob("page-*.png"), key=lambda p: int(p.stem.rsplit("-", 1)[1])
    )
    assert len(images) == len(pages) and images
    for first in range(0, len(images), 4):
        dim = (505, 660) if key == "report" else (755, 515)
        w, h = dim
        sheet = Image.new("RGB", ((w + 10) * 2, (h + 24) * 2), "#c4d1d4")
        pen = ImageDraw.Draw(sheet)
        for j, p in enumerate(images[first : first + 4]):
            x, y = (j % 2) * (w + 10) + 5, (j // 2) * (h + 24) + 19
            with Image.open(p) as img:
                sheet.paste(ImageOps.contain(img.convert("RGB"), dim), (x, y))
            pen.text((x, y - 15), f"{key} page {first + j + 1}", fill="#102c34")
        sheet.save(target / f"contact-{first + 1:02d}.jpg", quality=93)
    audit[key] = dict(
        file=pdf.name,
        sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        rendered_pages=len(pages),
        pages=pages,
        embedded_fonts=len(fonts),
    )
    audit[key]["fixed_probability_ledgers_checked"] = check_fixed_ledgers(extracted, key)
    if key == "report":
        for m in ("qwen", "phi"):
            h = primary[m]["natural"]["h1"]
            clean = re.sub(r"\s+", "", extracted)
            assert f"{h['wins']}/{h['n']}" in clean, (m, h["wins"], h["n"])
            for hypothesis, decision in primary[m]["decisions"].items():
                candidates = [
                    line.replace("−", "-").replace("‐", "-")
                    for line in extracted.splitlines()
                    if re.search(r"\b" + m.title() + r"\s+" + hypothesis + r"\b", line)
                ]
                raw, adj = (f"{decision[k]:.3g}" for k in ("raw", "holm"))
                label = "Supported" if decision["confirmed"] else "Unconfirmed"
                assert any(
                    raw in line and adj in line and label in line for line in candidates
                ), (m, hypothesis, candidates)
        audit[key]["printed_decisions_checked"] = 4
        urls = subprocess.check_output(["pdfinfo", "-url", pdf], text=True)
        refs = sorted(
            {
                target.replace(r"\%", "%")
                for target in re.findall(r"\\href\{([^}]+)\}", (doc / "references.bib").read_text())
            }
        )
        assert refs and all(u in urls for u in refs), [u for u in refs if u not in urls]
        audit[key]["bibliographic_links"] = refs
    else:
        examples = json.loads((out / "tables/illustrative_ledgers.json").read_text())
        for sample in examples:
            title = sample["family"] + " · " + sample["selection"]
            page = next(
                p
                for p in extracted.split("\f")
                if title.casefold() in " ".join(p.split()).casefold()
                and "post hoc example" in p.casefold()
            )
            for row in (sample["edge"], sample["residual"]):
                nums = [
                    f"{float(row[k]):.5f}" for k in ("AB1", "BA1", "AB2", "BA2")
                ] + [f"{float(row['contribution']):.7f}"]
                assert all(v in page.replace("−", "-") for v in nums), (title, nums)
        audit[key]["retrospective_probability_ledgers_checked"] = len(examples)
(out / "pdf_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
print({k: v["rendered_pages"] for k, v in audit.items()})
