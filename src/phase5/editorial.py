"""Outcome-blind transcription repair by the original local dialogue writer."""

import re
from .material import WRITERS, generate, Subject
from .common import *


def run(args, device):
    model = args[0]
    raw = read(DATA / f"writer_{model}.json")["rows"]
    cards = {(x["family"], x["side"], x["card"]): x for x in read(DATA / "cards.json")["rows"]}
    trouble = [x for x in raw if x["qa"] is None or re.search(r"[\u3400-\u9fff]", str(x["qa"]))]
    output = {}
    sub = Subject(model) if trouble else None
    for x in trouble:
        key = (x["family"], x["side"], x["card"])
        c = cards[key]
        observation = (
            read(DATA / "card_translations.json")
            .get("/".join(map(str, key)), {})
            .get("english", c["observation"])
        )
        prompt = f"Use only English, translating this scene if necessary. Topic: {c['topic']}. Scene: {observation}. Write two short lines in plain English about the scene. First line Q: then a question. Second line A: then a reply. Use English words only."
        trials = []
        for tail in ("", " No other text. Answer in a complete English sentence."):
            res = generate(sub, [prompt + tail], 90, 1)[0]
            trials.append(res)
            txt = res["text"].replace("**", "")
            m = re.search(r"(?:Q|Question):\s*(.+?\?)\s*(?:A|Answer):\s*([^\n]+)", txt, re.S | re.I)
            if not m:
                m = re.fullmatch(r"\s*(?:Q:\s*)?([^?\n]+\?)\s*(?:A:\s*)?([^\n]+)\s*", txt, re.S | re.I)
            if m and not re.search(r"[\u3400-\u9fff]", m.group()):
                break
        assert m and not re.search(r"[\u3400-\u9fff]", m.group()), (key, trials)
        output["/".join(map(str, key))] = dict(
            qa=[s.strip() for s in m.groups()], attempts=trials, prompt=prompt
        )
    put(DATA / f"editorial_{model}.json", output)
