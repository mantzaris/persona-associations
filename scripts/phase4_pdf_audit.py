"""Inspect page bounds, embedded fonts, numerical traces and original reference links; render every page."""

import hashlib, json, re, subprocess
from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image, ImageOps, ImageDraw

root = Path(__file__).resolve().parents[1]
doc = root / "report/phase4"
out = root / "results/ada_associations_v4"
qa = root / ".local/phase4/qa"


def read(n):
    return json.loads((out / n).read_text())


findings = read("findings.json")
cases = read("cases.json")
cards = read("figure_catalog.json")
evidence = {}
for short, stem in (("report", "Phase_4_Experimental_Report"), ("atlas", "Phase_4_Network_Atlas")):
    pdf = doc / (stem + ".pdf")
    dest = qa / short
    dest.mkdir(exist_ok=True, parents=True)
    for pat in ("page-*.png", "contact_*.jpg"):
        for old in dest.glob(pat):
            old.unlink()
    subprocess.run(
        ["pdftoppm", "-scale-to", "1580" if short == "report" else "1870", "-png", pdf, dest / "page"],
        check=True,
    )
    extracted = subprocess.check_output(["pdftotext", "-layout", pdf, "-"], text=True)
    (dest / "extracted.txt").write_text(extracted)
    texts = extracted.split("\f")
    pages = []
    links = []
    tree = ET.fromstring(subprocess.check_output(["pdftotext", "-bbox", pdf, "-"]))
    for i, page in enumerate(tree.findall(".//{*}page"), 1):
        w, h = (float(page.attrib[k]) for k in ("width", "height"))
        words = page.findall(".//{*}word")
        assert len(words) > 20, (short, i, len(words))
        if short == "report":
            # A short continuation from the temporal section previously occupied its own page.
            assert len(words) >= 70, ("report paragraph stranded on page", i, len(words))
        for word in words:
            x, y, X, Y = (float(word.attrib[k]) for k in ("xMin", "yMin", "xMax", "yMax"))
            assert x >= -1 and y >= -1 and X <= w + 1 and Y <= h + 1, (short, i, word.text)
        pages.append(dict(page=i, words=len(words), width=w, height=h))
    assert len(list(dest.glob("page-*.png"))) == len(pages)
    fonts = subprocess.check_output(["pdffonts", pdf], text=True).splitlines()[2:]
    assert fonts and all(r.split()[-5] == "yes" for r in fonts)
    log = (doc / "build" / (stem + ".log")).read_text()
    assert "undefined references" not in log and "Citation" not in "\n".join(
        s for s in log.splitlines() if "undefined" in s
    )
    if short == "report":
        pg = next(t for t in texts if "What the six registered tests decided" in " ".join(t.split()))
        for m, label in (("qwen", "Qwen"), ("phi", "Phi")):
            for h, q in findings[m]["decisions"].items():
                line = next(
                    s for s in pg.splitlines() if re.search(r"\b" + label + r"\s+" + h + r"\b", s)
                )
                assert (f"{q['holm_p']:.4f}" if q["holm_p"] >= 0.0001 else "0.0001") in line, (line, q)
        bib = (doc / "references.bib").read_text()
        hrefs = re.findall(r"\\href\{([^}]+)\}", bib)
        urls = subprocess.check_output(["pdfinfo", "-url", pdf], text=True)
        assert hrefs and all(v in urls for v in hrefs), [v for v in hrefs if v not in urls]
        links = sorted(hrefs)
    else:
        for z in cases:
            title = (
                "Post hoc ledger"
                if z["selection"].startswith("post hoc")
                else "Four-cell ledger " + z["family"]
            )
            pg = next(t for t in texts if title.upper() in " ".join(t.upper().split()))
            vals = [
                *(f"{v:.5f}" for v in z["cells"]),
                *(f"{v:.3f}" for v in z["mass"]),
                f"{z['error']:.6f}",
            ]
            assert all(v in pg for v in vals), (title, z["cue"], [v for v in vals if v not in pg])
        assert len(pages) == 2 + len(cards) + 5, (len(pages), len(cards))
    imgs = sorted(dest.glob("page-*.png"))
    for start in range(0, len(imgs), 4):
        thumb = (475, 615) if short == "report" else (725, 495)
        w, h = thumb
        sheet = Image.new("RGB", ((w + 16) * 2, (h + 25) * 2), "#cbd5d5")
        d = ImageDraw.Draw(sheet)
        for j, p in enumerate(imgs[start : start + 4]):
            x = (j % 2) * (w + 16) + 8
            y = (j // 2) * (h + 25) + 17
            with Image.open(p) as im:
                sheet.paste(ImageOps.contain(im.convert("RGB"), thumb), (x, y))
            d.text((x, y - 14), f"{short} {start + j + 1}", fill="#153743")
        sheet.save(dest / f"contact_{start + 1:02}.jpg", quality=95)
    evidence[short] = dict(
        file=pdf.name,
        sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        rendered=len(pages),
        pages=pages,
        embedded_font_objects=len(fonts),
        links=links,
    )
(out / "pdf_audit.json").write_text(json.dumps(evidence, indent=2) + "\n")
print({k: v["rendered"] for k, v in evidence.items()})
