"""Local English translations of mixed-script source cards for editorial retries."""

import re
from .material import Subject, generate
from .common import *


def run(args, device):
    rows = [
        x for x in read(DATA / "cards.json")["rows"] if re.search(r"[\u3400-\u9fff]", x["observation"])
    ]
    sub = Subject("phi")
    out = {}
    for row in rows:
        prompt = (
            "Translate the following entire sentence into simple English. Output the English sentence only.\n"
            + row["observation"]
        )
        res = generate(sub, [prompt], 70, 1)[0]
        s = res["text"].strip()
        assert len(s) > 5 and not re.search(r"[\u3400-\u9fff]", s), res
        out["/".join(map(str, (row["family"], row["side"], row["card"])))] = dict(
            english=s, raw=res, prompt=prompt
        )
    put(DATA / "card_translations.json", out)
