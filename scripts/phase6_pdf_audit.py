"""Render both documents and every vector plate for review and verify the reported primary values."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw
from phase6_vector_audit import verify as verify_primary_vectors, verify_case_plate

root = Path(__file__).resolve().parents[1]
release = root / "results/ada_associations_v6"
folder = root / "report/phase6"
qa = root / ".local/phase6/page_review"
qa.mkdir(parents=True, exist_ok=True)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--record", action="store_true")
args = parser.parse_args()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def render(p, dest, dpi):
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest, prefix="render-") as fresh:
        subprocess.run(
            ["pdftoppm", "-r", str(dpi), "-png", str(p), str(Path(fresh) / "page")], check=True
        )
        pages = sorted(Path(fresh).glob("page-*.png"), key=lambda p: int(p.stem.split("-")[-1]))
        return [page.replace(dest / page.name) for page in pages]


def contact(pages, label, size, columns=2, batch=4):
    for a in range(0, len(pages), batch):
        subset = pages[a : a + batch]
        w, h = size
        sheet = Image.new(
            "RGB", (columns * w, ((len(subset) + columns - 1) // columns) * (h + 24)), "#DCE3E3"
        )
        drawing = ImageDraw.Draw(sheet)
        for j, (title, path) in enumerate(subset):
            px = (j % columns) * w
            py = (j // columns) * (h + 24)
            with Image.open(path) as im:
                im.thumbnail((w - 8, h - 8), Image.Resampling.LANCZOS)
                sheet.paste(im, (px + (w - im.width) // 2, py + 2))
            drawing.text((px + 6, py + h + 1), title, fill="#102A2E")
        sheet.save(qa / (label + f"-contact-{a // batch + 1:02}.jpg"), quality=90)


def bounds(p):
    x = ET.fromstring(subprocess.check_output(["pdftotext", "-bbox", str(p), "-"]))
    info = []
    for page in x.findall(".//{*}page"):
        width, height = float(page.attrib["width"]), float(page.attrib["height"])
        words = page.findall(".//{*}word")
        assert words
        for word in words:
            assert float(word.attrib["xMin"]) > -1 and float(word.attrib["yMin"]) > -1, (
                p,
                word.text,
            )
            assert (
                float(word.attrib["xMax"]) < width + 1 and float(word.attrib["yMax"]) < height + 1
            ), (p, word.text)
        info.append(len(words))
    return info


def canonical(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(str.maketrans({"−": "-", "–": "-", "‑": "-", " ": " "}))
    return re.sub(r"\s+", " ", text).strip()


def navigation(pdf, page, expected):
    payload = subprocess.check_output(
        ["pdftohtml", "-xml", "-i", "-stdout", str(pdf)], stderr=subprocess.DEVNULL
    )
    document = ET.fromstring(payload)
    guide = document.find(f"page[@number='{page}']")
    destinations = []
    for link in guide.iter("a"):
        label = canonical("".join(link.itertext()))
        match = re.fullmatch(r"p\.\s*(\d+)", label)
        if match:
            shown = int(match.group(1))
            target = int(link.get("href").rsplit("#", 1)[1])
            assert shown == target, (pdf, shown, target)
            destinations.append(target)
    assert len(set(destinations)) == expected, (pdf, destinations)
    named = subprocess.check_output(["pdfinfo", "-dests", str(pdf)], text=True)
    bookmark_pages = [
        int(s) for s in re.findall(r'^\s*(\d+)\s+\[.*"p6-section-\d+\.1"', named, re.M)
    ]
    assert set(destinations) <= set(bookmark_pages)
    return dict(
        index_page=page,
        verified_links=len(destinations),
        distinct_destinations=sorted(set(destinations)),
        section_bookmarks=len(bookmark_pages),
    )


def probability_text(value):
    return f"{value:.3g}" if value < 0.001 else f"{value:.4f}"


records = {}
texts = {}
page_texts = {}
for pdf in sorted(folder.glob("Phase_6*.pdf")):
    name = pdf.stem
    pages = render(pdf, qa / name, 118)
    speclist = bounds(pdf)
    assert len(pages) == len(speclist)
    docs = [(f"{name}  {i}", p) for i, p in enumerate(pages, 1)]
    contact(docs, name, (640, 822))
    text = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True)
    texts[name] = canonical(text)
    page_texts[name] = [canonical(chunk) for chunk in text.split("\f") if chunk.strip()]
    assert "??" not in text
    records[name] = dict(
        pdf_sha256=sha(pdf),
        pages=len(pages),
        words_per_page=speclist,
        navigation=navigation(pdf, 2, 41) if name.endswith("Atlas") else navigation(pdf, 1, 9),
        page_sha256=[sha(p) for p in pages],
    )
assert len(records) == 2
main = json.loads((release / "primary.json").read_text())
reported = texts["Phase_6_Experimental_Report"]
for m, obj in main.items():
    r = obj["populations"]["natural"]
    for target in (
        f"{100 * r['graph']['mean']:.1f}",
        f"{100 * r['baseline']['mean']:.1f}",
        f"{100 * r['null']['mean']:.1f}",
        str(r["n"]),
    ):
        assert target in reported, target
    for hyp in ("h1", "h2"):
        result = r[hyp]
        cells = [
            {"qwen": "Qwen", "phi": "Phi"}[m],
            hyp.upper(),
            probability_text(result["p"]),
            probability_text(result["adjusted_p"]),
            "Supported" if result["supported"] else "Unsupported",
        ]
        assert " ".join(cells) in reported, cells
for section in ("Withheld", "community", "Reproducibility", "References", "H2", "Phase 5"):
    assert section.lower() in reported.lower(), section
references = [r["url"] for r in json.loads((root / "data/phase6/literature.json").read_text())]
urls = subprocess.check_output(
    ["pdfinfo", "-url", str(folder / "Phase_6_Experimental_Report.pdf")], text=True
)
assert len(references) == len(set(references)) and all(url in urls for url in references), [
    u for u in references if u not in urls
]
atlas = texts["Phase_6_Network_Atlas"]
assert all(s in atlas.lower() for s in ("banana", "memory", "river", "chef", "piano", "gephi"))
case_count = 0
leader_count = 0
cases = json.loads((release / "networks/cases.json").read_text())
for m, selections in cases.items():
    subject = {"qwen": "Qwen", "phi": "Phi"}[m]
    for entry in selections:
        candidates = [
            page
            for page in page_texts["Phase_6_Network_Atlas"]
            if entry["family"] in page and subject in page and "W2 AB" in page
        ]
        assert candidates, (m, entry["family"])
        leaders = entry["named_leaders"]
        printed = ", ".join(
            f"{word} ({100 * value:.2f}%)"
            for word, value in zip(leaders["leading_words"], leaders["probabilities"])
        )
        assert any(printed in page for page in candidates), (m, entry["family"], printed)
        leader_count += len(leaders["leading_words"])
        for edge in entry["predictions"]:
            numbers = " ".join(
                (
                    f"{edge['predicted']:.5f}",
                    f"{edge['actual']:.5f}",
                    f"{100 * edge['p'][2]:.2f}",
                    f"{100 * edge['p'][3]:.2f}",
                    edge["kind"].capitalize(),
                )
            )
            matches = [
                page
                for page in candidates
                if re.search(
                    re.escape(edge["cue"])
                    + r"\s*.{0,4}\s*"
                    + re.escape(edge["response"])
                    + r"\s+"
                    + re.escape(numbers),
                    page,
                )
            ]
            assert matches, (subject, entry["family"], edge["cue"], edge["response"], numbers)
            case_count += 1
plots = []
figures = {}
for pdf in sorted((root / "figures/phase6").glob("*.pdf")):
    svg = pdf.with_suffix(".svg")
    assert svg.is_file()
    pix = render(pdf, qa / "figures" / pdf.stem, 108)
    assert len(pix) == 1
    plots.append((pdf.stem, pix[0]))
    figures[pdf.stem] = dict(pdf_sha256=sha(pdf), svg_sha256=sha(svg))
contact(plots, "figures", (660, 415), columns=2, batch=6)
receipt = dict(
    documents=records,
    vector_pairs=figures,
    checked_original_publication_links=len(references),
    verified_printed_hypotheses=4,
    primary_vector_coordinates=verify_primary_vectors(root, main),
    verified_printed_edge_rows=case_count,
    verified_plotted_case_arrows=sum(
        verify_case_plate(
            root / "figures/phase6" / ("case_edges_" + m + "_" + entry["role"] + ".svg"), entry
        )
        for m, entries in cases.items()
        for entry in entries
    ),
    verified_printed_leading_words=leader_count,
    procedure="Rendered each PDF page at 118 dpi and every figure at 108 dpi. Verified word bounds, numeric primary values, section headings, matched SVG/PDF pairs and native files.",
)
(qa / "render_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
if args.record:
    (release / "pdf_verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("Rendered", {k: v["pages"] for k, v in records.items()}, "and", len(figures), "figure pairs")
