"""Render every research page and figure, and independently read printed claims and SVG intervals."""

from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[1]
out = root / "results/ada_associations_v7"
fig = root / "figures/phase7"
rep = root / "report/phase7"
qa = root / ".local/phase7/page_review"
qa.mkdir(parents=True, exist_ok=True)
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def canon(s):
    s = unicodedata.normalize("NFKC", s).translate(
        str.maketrans({"−": "-", "–": "-", "‑": "-", " ": " "})
    )
    return re.sub(r"\s+", " ", s).strip()


def render(path, dest, dpi):
    dest.mkdir(parents=True, exist_ok=True)
    for page in dest.glob("p-[0-9]*.png"):
        page.unlink()
    subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi), str(path), str(dest / "p")], check=True
    )
    return sorted(dest.glob("p-*.png"), key=lambda a: int(a.stem.split("-")[-1]))


def contact(pages, name, w, h, batch=4):
    for previous in qa.glob(name + "_contact_[0-9]*.jpg"):
        previous.unlink()
    for start in range(0, len(pages), batch):
        use = pages[start : start + batch]
        cols = 2
        rows = (len(use) + 1) // 2
        im = Image.new("RGB", (cols * w, rows * (h + 22)), "#DCE4E3")
        d = ImageDraw.Draw(im)
        for i, (p, text) in enumerate(use):
            x = (i % 2) * w
            y = (i // 2) * (h + 22)
            with Image.open(p) as src:
                src.thumbnail((w - 10, h - 6))
                im.paste(src, (x + (w - src.width) // 2, y + 4))
            d.text((x + 7, y + h + 1), text, fill="#203B45")
        im.save(qa / (name + f"_contact_{start // batch + 1:02}.jpg"), quality=92)


def bounds(pdf):
    xml = ET.fromstring(subprocess.check_output(["pdftotext", "-bbox", str(pdf), "-"]))
    ns = []
    for page in xml.findall(".//{*}page"):
        w = float(page.get("width"))
        h = float(page.get("height"))
        words = page.findall(".//{*}word")
        assert words, pdf
        for node in words:
            assert (
                float(node.get("xMin")) >= -1
                and float(node.get("xMax")) <= w + 1
                and float(node.get("yMin")) >= -1
                and float(node.get("yMax")) <= h + 1
            ), (pdf, node.text)
        ns.append(len(words))
    return ns


def primary_vectors():
    pretty = ET.parse(fig / "F_prospective_outcomes.svg")
    main = json.loads((out / "primary.json").read_text())["models"]
    errors = []
    coords = 0
    for idx, metric in enumerate(("accuracy", "cos"), 1):
        group = pretty.find(".//*[@id='axes_" + str(idx) + "']")
        ticks = []
        for node in group.iter():
            if not node.get("id", "").startswith("ytick_"):
                continue
            label = node.find(".//{*}text")
            use = node.find(".//{*}use")
            if label is not None and use is not None:
                ticks.append(
                    (
                        float("".join(label.itertext()).replace("−", "-")),
                        float(use.get("y")),
                    )
                )
        ticks.sort()
        (lo, yl), (hi, yh) = ticks[0], ticks[-1]
        assert hi > lo and yl > yh
        position = lambda v: yl + (yh - yl) * (v - lo) / (hi - lo)
        for m in ("qwen", "phi"):
            for key, v in main[m]["natural"]["methods"].items():
                prefix = "registered-" + metric + "-" + m + "-" + key
                point = group.find(".//*[@id='" + prefix + "-point']/.//{*}use")
                line = group.find(".//*[@id='" + prefix + "-interval']/.//{*}path")
                xy = re.findall(r"[ML]\s*([-+.\deE]+)\s+([-+.\deE]+)", line.get("d"))
                assert len(xy) == 2
                for value, name in zip(
                    (point.get("y"), xy[0][1], xy[1][1]), ("mean", "lo", "hi")
                ):
                    errors.append(abs(float(value) - position(v[metric][name])))
                    coords += 1
    assert max(errors) < 0.00012, max(errors)
    return dict(plotted_coordinates=coords, maximum_error_points=max(errors))


def main():
    docs = {}
    texts = {}
    for pdf in sorted(rep.glob("*.pdf")):
        pages = render(pdf, qa / pdf.stem, 100)
        counts = bounds(pdf)
        assert len(pages) == len(counts)
        raw = subprocess.check_output(
            ["pdftotext", "-layout", str(pdf), "-"], text=True
        )
        texts[pdf.stem] = [canon(p) for p in raw.split("\f") if p.strip()]
        contact(
            [(p, pdf.stem + f" · p. {i + 1}") for i, p in enumerate(pages)],
            pdf.stem,
            520,
            630,
        )
        log = (rep / "build" / (pdf.stem + ".log")).read_text(errors="replace")
        warnings = re.findall(r"Overfull \\[hv]box[^\n]*", log)
        assert not warnings, (pdf, warnings[:8])
        assert "undefined references" not in log and "multiply defined" not in log
        docs[pdf.stem] = dict(
            pages=len(pages),
            words_by_page=counts,
            rendered_sha256=[sha(p) for p in pages],
        )
    assert len(docs) == 2
    exp = texts["Phase_7_Experimental_Report"]
    atlas = texts["Phase_7_Network_Atlas"]
    urls = subprocess.check_output(
        ["pdfinfo", "-url", str(rep / "Phase_7_Experimental_Report.pdf")], text=True
    )
    lit = json.loads((root / "data/phase7/literature.json").read_text())
    missing = [x["url"] for x in lit if x["url"] not in urls]
    assert not missing, missing
    d = json.loads((out / "primary.json").read_text())
    for r in d["decisions"]:
        h = "H1 recovery" if r["hypothesis"] == "h1" else "H2 advantage"
        decision = "Supported" if r["supported"] else "Unconfirmed"
        pr = r["model"].title() + " " + h + " " + str(r["n"])
        assert any(pr in p and decision in p for p in exp), (pr, decision)
    checked = 0
    for m, rows in json.loads((out / "networks/cases.json").read_text()).items():
        for row in rows:
            candidates = [
                p for p in atlas if row["id"] in p and ("I / " + m.upper()) in p and "W1 AB" in p
            ]
            assert candidates, (m, row["id"])
            for w in row["concepts"]:
                num = " ".join(f"{v:.3g}" for v in w["probabilities"])
                assert any(
                    w["cue"] + " " + w["response"] + " " + num in p for p in candidates
                ), (m, row["id"], w, num)
                checked += 4
    figs = {}
    images = []
    for pdf in sorted(fig.glob("*.pdf")):
        assert pdf.with_suffix(".svg").is_file()
        svg = ET.parse(pdf.with_suffix(".svg"))
        assert svg.getroot().get("viewBox")
        p = render(pdf, qa / ("figure_" + pdf.stem), 104)
        assert len(p) == 1
        images.append((p[0], pdf.stem))
        figs[pdf.name] = sha(p[0])
    contact(images, "figures", 640, 400)
    receipt = dict(
        reports=docs,
        figures=figs,
        primary_vectors=primary_vectors(),
        printed_case_probabilities=checked,
        external_publication_links=len(lit),
        phase7_decisions=4,
        render_tool="Poppler",
    )
    if sys.argv[1:] == ["--record"]:
        (out / "pdf_verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    else:
        assert not sys.argv[1:]
    print(
        "Verified",
        sum(r["pages"] for r in docs.values()),
        "report pages,",
        len(figs),
        "standalone plates and",
        checked,
        "printed probabilities.",
    )


if __name__ == "__main__":
    main()
