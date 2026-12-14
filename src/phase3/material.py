"""Fixed seed cues, disjoint topics, prompts and independent behavioral instruments."""

import re
from .common import read, P2

DOMAINS = {
    "animals": "otter raven turtle horse bee sheep ant whale",
    "occupations": "chef nurse pilot judge baker tailor farmer painter",
    "nature": "river storm leaf meadow cloud frost forest tide",
    "geography": "island valley desert border coast mountain atlas canyon",
    "social": "friend neighbor parent guest rival mentor family stranger",
    "objects": "key chair lamp spoon bottle knife mirror blanket",
    "music": "piano drum violin rhythm melody trumpet choir flute",
    "science": "atom orbit cell prism fossil magnet gravity crystal",
    "technology": "screen cable sensor pixel keyboard engine battery cursor",
    "activities": "cooking walking reading sewing washing planting climbing dancing",
    "abstract": "chance balance memory time pattern meaning limit change",
    "values": "trust justice honesty loyalty courage patience fairness dignity",
    "actions": "gather fold carry open listen swim draw build",
    "materials": "copper clay paper glass wool silk marble rubber",
    "emotions": "joy fear anger hope grief surprise pride relief",
    "reasoning": "proof doubt clue rule inference puzzle evidence logic",
    "institutions": "court library school hospital museum bank council theater",
    "experience": "birthday journey dream lesson welcome farewell meal holiday",
}
SEEDS = [w for v in DOMAINS.values() for w in v.split()]
assert len(SEEDS) == len(set(SEEDS)) == 144
DOMAIN = {w: k for k, v in DOMAINS.items() for w in v.split()}
CORE = "chef nurse river island friend key piano atom screen cooking memory trust fold copper joy proof library dream".split()
OLD = read(P2 / "panel.json")[:32]
PROMPTS = (
    "What is the first word you associate with {}? Reply with one word.",
    "Think of {}. Give the first associated word that comes to mind.",
    "For the cue {}, respond with a single word that goes with it.",
    "Write one immediate word association for {}. No explanation.",
)
DISC_CONTEXTS = {
    "inventory": [
        ("What happened in the store room?", "A clerk dated the ledger and returned it to the shelf.")
    ],
    "postcard": [
        ("What did the traveller send?", "A short note described the walk to the village square.")
    ],
    "validation1": [
        ("What did the usher record?", "The evening event ended on schedule and the doors were closed.")
    ],
    "validation2": [
        ("What did the visitor notice?", "There was a small mark beside the number on the ticket.")
    ],
    "validation3": [
        ("How did the appointment finish?", "Both copies were signed before the visitors left the room.")
    ],
}


def messages(turns):
    return [dict(role=role, content=s) for q, a in turns for role, s in (("user", q), ("assistant", a))]


def canonical(s):
    return " ".join(s.strip().strip(" .!?\"'“”‘’").lower().split())


def valid_form(s):
    return bool(re.fullmatch(r"[a-z]+(?:[-' ][a-z]+){0,2}", s))
