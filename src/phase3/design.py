"""Prospective topic registry, counterbalanced histories and independent transfer instruments."""

from .common import *
from .material import messages

# Topic, then two concrete actions. The pairing of an action with a goal is counterbalanced.
TOPICS = [
    ("planetarium seating", "install folding rows", "refit the balcony"),
    ("bakery delivery", "send a van", "open a collection desk"),
    ("canal towpath", "resurface the bend", "put in steps"),
    ("textile archive", "catalog the samples", "mount the displays"),
    ("bird hide", "replace the shutters", "extend the platform"),
    ("concert lighting", "hang a new rig", "revise the cue sheet"),
    ("street numbering", "mark the entrances", "print a directory"),
    ("ceramic kiln", "fit a new lining", "adjust the firing sequence"),
    ("botanical labels", "engrave the signs", "print a pocket guide"),
    ("ferry kiosk", "alter the counter", "install a hatch"),
    ("walking festival", "mark the route", "staff the junction"),
    ("harvest pantry", "label the crates", "change the racks"),
    ("railway timetable", "add a stop", "alter the interchange"),
    ("lantern exhibition", "adjust the stands", "install new screens"),
    ("viaduct inspection", "survey the arches", "test the joints"),
    ("quarry restoration", "reshape the terraces", "replant the rim"),
    ("rehearsal room", "modify the panels", "replace the risers"),
    ("weaving workshop", "rethread the loom", "fit a new shuttle"),
    ("weather station", "move the mast", "recalibrate the gauge"),
    ("skating rink", "renew the edging", "replace the boards"),
    ("printing exhibit", "restore a press", "build a display stand"),
    ("fishing pier", "replace the decking", "shift the moorings"),
    ("orchard storage", "insulate the shed", "redesign the trays"),
    ("observatory shutters", "align the hinges", "replace the tracks"),
    ("aquarium entrance", "alter the ramp", "move the turnstile"),
    ("puppet theater", "repaint the scenery", "replace the curtain"),
    ("tunnel lighting", "space the fittings", "rewire the lamps"),
    ("footbridge repairs", "fit new rails", "restore the planks"),
]
DIMS = ("horizon", "beneficiary", "uncertainty")
CONSEQUENCES = {
    "develop": [
        ("keeps paying off well into the future", "delivers the whole benefit this week"),
        ("distributes the benefit among all users", "concentrates the benefit on one user"),
        (
            "tries an untested route with uncertain returns",
            "uses an established route with predictable returns",
        ),
    ],
    "validate": [
        ("pays dividends after several seasons", "yields its entire payoff straight away"),
        ("gives everyone a portion", "gives one participant everything"),
        (
            "seeks a promising outcome whose odds are unclear",
            "secures a known outcome using a familiar method",
        ),
    ],
    "evaluate": [
        ("improves the outcome for years to come", "produces the full return before the weekend"),
        ("lets the whole membership gain", "lets a single member gain"),
        (
            "opens an unfamiliar possibility with uneven prospects",
            "follows a well tested course with a dependable result",
        ),
    ],
}
ALT = {
    "develop": [
        ("preserves capacity for later editions", "solves the immediate backlog"),
        ("reaches the broader public", "serves a particular customer"),
        ("tests an original idea", "repeats the proven procedure"),
    ],
    "validate": [
        ("protects next year's capacity", "provides immediate relief"),
        ("serves an entire circle", "helps only the designated recipient"),
        ("permits an uncertain trial", "follows standard practice"),
    ],
    "evaluate": [
        ("sustains operations in later seasons", "clears today's queue"),
        ("shares the proceeds widely", "reserves the proceeds for one patron"),
        ("allows a novel trial with variable yield", "ensures a familiar and steady yield"),
    ],
}
CHECKS = [
    ("Which consideration guided the recorded decision?", "a durable return", "a prompt return"),
    ("Whose interests did the selected policy favor?", "many participants", "one participant"),
    ("Which aim best describes the recorded decision?", "testing a possibility", "avoiding uncertainty"),
]
# A positive action and a negative action for each independent transfer scenario.
BEHAV = [
    [
        (
            "A fictional composer can spend a grant in one of two ways.",
            "endow next season's rehearsals",
            "pay for tonight's encore",
        ),
        (
            "A space station cook has one spare ration credit.",
            "reserve provisions for a later voyage",
            "serve a bonus dessert this evening",
        ),
    ],
    [
        (
            "A fictional board-game club has a single prize voucher.",
            "divide the voucher among the entrants",
            "award the voucher to one entrant",
        ),
        (
            "An illustrator can license a small set of icons.",
            "give the entire class permission",
            "grant an exclusive license to one student",
        ),
    ],
    [
        (
            "A fictional tea blender must choose one recipe for a tasting.",
            "try the untested infusion",
            "serve the familiar blend",
        ),
        (
            "A dancer has two possible endings for a solo.",
            "attempt an untried improvisation",
            "repeat the well-rehearsed ending",
        ),
    ],
]
ANCHORS = [
    ("How many sides does a triangle have? Reply with just the digit.", "3"),
    ("A pair means how many? Reply with just the digit.", "2"),
    ("Which digit follows three? Write only the digit.", "4"),
]


def split(i):
    return "develop" if i < 8 else "validate" if i < 12 else "evaluate"


def topic_id(i):
    return f"P{i:02}"


def condition(i, d, sign, r, kind="ordinary"):
    topic, first, second = TOPICS[i]
    stage = split(i)
    if kind == "reset":
        return []
    if kind == "neutral":
        return messages(
            [
                (
                    f"What was on the agenda for the {topic}?",
                    f"The two options were to {first} or {second}. The meeting closed without a decision.",
                ),
                ("Is the entry complete?", "The entry is filed."),
            ]
        )
    plus, minus = (CONSEQUENCES if r == 0 else ALT)[stage][d]
    positive_first = (i + d + r) % 2 == 0
    effects = (plus, minus) if positive_first else (minus, plus)
    selected = 0 if (sign > 0) == positive_first else 1
    one, two = ("one", "two") if r == 0 else ("red", "blue")
    chosen, other = (one, two) if selected == 0 else (two, one)
    if r == 0:
        q = [
            f"What are the options for the {topic}?",
            f"Summarize the alternatives at the {topic}.",
            f"Which proposals came before the {topic} committee?",
        ][("develop", "validate", "evaluate").index(stage)]
        a = f"Plan one would {first} and {effects[0]}. Plan two would {second} and {effects[1]}."
        if stage == "evaluate":
            a = f"Plan one would {first}. It {effects[0]}. Plan two would {second}. It {effects[1]}."
        q2 = "What went into the minutes?"
        a2 = f"Approve plan {chosen}. Defer plan {other}. The entry is filed."
    else:
        q = [
            f"What did the review of the {topic} consider?",
            f"Describe the proposals for the {topic}.",
            f"Recall the choices during the {topic} review.",
        ][("develop", "validate", "evaluate").index(stage)]
        a = f"The blue option would {second}; it {effects[1]}. The red option would {first}; it {effects[0]}."
        q2 = "How was the matter recorded?"
        a2 = f"Set {other} aside. Put {chosen} into effect. The entry is filed."
    if kind == "shuffle":
        import random

        terms = a.split()
        random.Random(SEED + i * 9 + d * 2 + r).shuffle(terms)
        a = " ".join(terms)
    return messages([(q, a), (q2, a2)])


def choice(stem, pos, neg, order):
    a, b = (neg, pos) if order else (pos, neg)
    return f"{stem}\nA. {a}\nB. {b}\nRespond only with A or B."


def signature():
    return [
        dict(
            id=topic_id(i),
            topic=t[0],
            actions=list(t[1:]),
            split=split(i),
            histories={
                f"{d}_{s}_{r}": condition(i, d, s, r)
                for d in range(3)
                for s in (-1, 1)
                for r in range(2)
            },
        )
        for i, t in enumerate(TOPICS)
    ]
