"""Formatting of already computed measurements for the internal TeX publications."""

from .common import ROOT, OUT, DATA, read
from .charts import names

TARGET = ROOT / "report/phase6/generated"
MODELS = ("qwen", "phi")
SHORT = {"qwen": "Qwen", "phi": "Phi"}
ESC = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "–": "--",
    "—": "---",
    "−": "-",
    "→": r"\(\to\)",
    "’": "'",
    "‘": r"\textquoteleft{}",
    "“": r"\textquotedblleft{}",
    "”": "''",
    "×": r"\(\times\)",
    "·": r"\(\cdot\)",
    "Δ": r"\(\Delta\)",
    "≤": r"\(\leq\)",
}
ESC.update({"√": r"\(\sqrt{}\)", "⁶": r"\textsuperscript{6}", "⁻": r"\textsuperscript{-}"})


def esc(x):
    import re

    terms = {
        "Δ√p": r"\(\Delta\sqrt{p}\)",
        "×10⁻⁶": r"\(\times10^{-6}\)",
        "×10⁶": r"\(\times10^{6}\)",
    }
    chars = []
    for c in re.findall(r"Δ√p|×10⁻⁶|×10⁶|[\s\S]", str(x)):
        if c in terms:
            chars.append(terms[c])
            continue
        if 0x3000 <= ord(c) <= 0x9FFF:
            chars.append(r"\begin{CJK*}{UTF8}{gbsn}" + c + r"\end{CJK*}")
        else:
            chars.append(ESC.get(c, c))
    return "".join(chars)


def emit(name, source):
    TARGET.mkdir(exist_ok=True, parents=True)
    (TARGET / (name + ".tex")).write_text(
        "\n".join(s.rstrip() for s in source.strip().splitlines()) + "\n"
    )


def para(msg):
    return esc(msg) + "\n\n"


def panel(title, msg):
    return r"\panel{" + esc(title) + "}{" + esc(msg) + "}\n"


def page(kind, title):
    return r"\page{" + esc(kind) + "}{" + esc(title) + "}\n"


def plate(name, height=".58"):
    return r"\plate{" + name + "}{" + height + "}\n"


def caption(msg):
    return r"\captext{" + esc(msg) + "}\n"


def table(headers, rows, width=None):
    columns = width or "Y" * len(headers)
    out = [
        r"{\small\setlength{\tabcolsep}{4pt}\begin{tabularx}{\linewidth}{@{}"
        + columns
        + r"@{}}\toprule",
        " & ".join(r"\textbf{" + esc(v) + "}" for v in headers) + r" \\ \midrule",
    ]
    for row in rows:
        assert len(row) == len(headers), row
        out.append(" & ".join(esc(v) for v in row) + r" \\")
    out.extend([r"\bottomrule\end{tabularx}}", r"\par\vspace{.35em}"])
    return "\n".join(out) + "\n"


def num(x, d=3, scale=1):
    if x is None:
        return "unavailable"
    return f"{x * scale:.{d}f}"


def mean(x, d=3, scale=1):
    return num(x["mean"], d, scale)


def ci(x, d=3, scale=1):
    if not x["n"]:
        return "unavailable"
    return mean(x, d, scale) + " [" + num(x["lo"], d, scale) + ", " + num(x["hi"], d, scale) + "]"


def pct(x):
    return mean(x, 1, 100) + "%"


def pval(x):
    if x < 0.001:
        return f"{x:.3g}"
    return f"{x:.4f}"


def effect(x):
    return ci(x, 1, 100)


def lab(k):
    return names(k).replace("· ", "")


def fetch(name):
    return read(OUT / (name + ".json"))


def elem(rows, key, value):
    return next(r for r in rows if r[key] == value)
