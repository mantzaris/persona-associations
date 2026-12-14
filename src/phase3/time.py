"""Matched-length visible-history trajectories with an independent endpoint readout."""

import hashlib
import time as clock
from .common import *
from .material import messages, PROMPTS
from .design import condition
from .generation import Subject
from .assay import check_lock

# Each topic has two exposition phrases and two different descriptions for endpoint testing.
ORDINARY = [
    (
        "glass cutting",
        "A wheel scores the pane|The edge breaks along the line|A diamond marks the glass|The glazier separates the sheet",
        "hill walking",
        "Boots follow a ridge|The path climbs the slope|Hikers ascend the summit|A trail crosses the moor",
    ),
    (
        "bread proofing",
        "The dough rises slowly|Warmth expands the loaf|Yeast releases bubbles|The baker rests the dough",
        "star maps",
        "Dots trace a constellation|The chart marks the pole|A telescope follows a star|The atlas plots the sky",
    ),
    (
        "clockwork",
        "The spring drives a gear|An escapement releases a tooth|The pendulum ticks steadily|Meshed wheels turn together",
        "rock pools",
        "Seaweed lines the pool|A crab hides below|The tide uncovers shells|Small fish swim inland",
    ),
    (
        "bookbinding",
        "Thread holds folded sheets|Glue seals the spine|The binder stitches pages|Boards protect the volume",
        "kite flying",
        "A tail steadies the frame|Wind lifts the kite|The line pulls taut|Paper catches the breeze",
    ),
    (
        "rice planting",
        "Seedlings stand in rows|Water covers the paddy|Workers transplant shoots|The field fills with water",
        "viola tuning",
        "The peg changes tension|The bow sounds a string|A player matches pitch|The bridge supports strings",
    ),
    (
        "bird ringing",
        "A band marks the leg|The bird flies onward|A number identifies a finch|Researchers release the swallow",
        "marble carving",
        "A mallet strikes the chisel|Dust gathers beneath the block|The sculptor cuts stone|A polished surface gleams",
    ),
    (
        "coffee roasting",
        "Heat browns the beans|A drum turns the batch|Smoke leaves the roaster|A bean cracks under heat",
        "canal locks",
        "A gate holds the water|The chamber lifts a boat|A paddle fills the lock|The barge rises slowly",
    ),
    (
        "map folding",
        "A crease crosses the sheet|Panels line up at the edge|The paper folds inward|The legend stays visible",
        "goat herding",
        "A bell hangs from a collar|The animals cross a slope|The herd browses scrub|A kid follows its mother",
    ),
    (
        "tapestry dyeing",
        "A vat holds the pigment|The yarn absorbs color|The dyer rinses threads|The skeins dry outside",
        "radio repair",
        "A coil tunes the signal|The dial turns smoothly|The technician tests a valve|The aerial picks up noise",
    ),
    (
        "ice skating",
        "A blade carves the ice|The skater glides forward|A turn traces an arc|The rink shines brightly",
        "pear sorting",
        "The bruised fruit goes aside|Ripe pears fill a crate|The packer grades fruit|The orchard sends baskets",
    ),
    (
        "sail making",
        "A seam joins the cloth|The luff takes the wind|Canvas stretches on deck|The sailmaker threads a needle",
        "cave mapping",
        "The lamp lights a passage|A survey marks the chamber|A rope drops below|The cave wall curves",
    ),
    (
        "choir practice",
        "The sopranos hold a note|The conductor gives a beat|Voices blend in harmony|The singers breathe together",
        "tile laying",
        "A spacer sets the gap|Grout fills each joint|The setter spreads mortar|A level checks the row",
    ),
    (
        "wool carding",
        "The comb separates fibers|A roll leaves the carder|Soft fleece is teased apart|The spinner gathers wool",
        "tram dispatch",
        "The tram approaches a stop|A signal clears the track|The driver rings a bell|A carriage crosses town",
    ),
    (
        "candle molding",
        "Wax fills the mold|A wick hangs inside|The chandler pours wax|A flame melts the taper",
        "stone skipping",
        "A flat pebble leaves the hand|The surface ripples outward|A stone bounces across water|The throw follows a low arc",
    ),
]


def topic_number(i):
    return i if i < 4 else i + 4 if i < 6 else i + 6


def schedule(horizon):
    def extend(x):
        return (x * ((horizon + len(x) - 1) // len(x)))[:horizon]

    x = {
        "plus": [1] * horizon,
        "minus": [-1] * horizon,
        "switch": extend([-1] * 8 + [1] * 8),
        "reversal": extend([1] * 8 + [-1] * 16 + [1] * 8),
        "alternate": extend([-1, 1]),
        "mixture": extend([-1] * 4 + [-1, -1, 1, -1] + [-1, 1, 1, 1] + [1] * 4),
        "wash_plus": [1] * 8 + [0] * 8,
        "wash_minus": [-1] * 8 + [0] * 8,
    }
    for k, prefix in enumerate(([-1] * 4 + [1] * 4, [1] * 4 + [-1] * 4, [-1, 1] * 4, [1, -1] * 4)):
        x["permutation" + str(k)] = prefix + [0] * 8
    return x


def texts(kind, i):
    if kind == "ordinary":
        a, aa, b, bb = ORDINARY[i]
        return {
            1: aa.split("|"),
            -1: bb.split("|"),
            0: ["The entry stays on file", "The clerk checks the page"] * 2,
        }
    # Alternate descriptions express the same priority. Use choices without explicit persona instructions.
    from .design import CONSEQUENCES, ALT, split

    j = topic_number(i)
    d = i % 3
    from .design import TOPICS

    topic = TOPICS[j][0]
    extra = [
        (("years of use", "today's payout"), ("a lasting reserve", "an immediate dividend")),
        (("everyone's access", "one owner's access"), ("a common allotment", "a private award")),
        (
            ("a promising experiment", "a dependable routine"),
            ("an uncertain opportunity", "a familiar guarantee"),
        ),
    ]
    out = {}
    for s in (1, -1):
        choice = 0 if s == 1 else 1
        out[s] = [
            f"For {topic}, choose the option that {bank[split(j)][d][choice]}."
            for bank in (CONSEQUENCES, ALT)
        ]
        pair1, pair2 = extra[d]
        out[s] += [
            f"For {topic}, keep {pair1[choice]} ahead of {pair1[1 - choice]}.",
            f"The {topic} team preferred {pair2[choice]} over {pair2[1 - choice]}.",
        ]
    out[0] = [f"The {topic} entry stays on file.", f"The {topic} clerk checks the page."] * 2
    return out


ENDINGS = [
    "",
    " Filed.",
    " Logged.",
    " As recorded.",
    " That is all.",
    " The entry stands.",
    " This is on file.",
    " This is on the record.",
    " The clerk recorded this today.",
    " The clerk put this detail on file.",
    " The entry was recorded for the next meeting.",
    " A copy of the current record is now on file.",
    " A copy of the current record is now on file for the next meeting.",
]


def matched_texts(reader, kind, i):
    data = texts(kind, i)
    options = {}
    for s in (1, -1, 0):
        for j, body in enumerate(data[s]):
            text = body.rstrip(".") + "."
            choices = {}
            for end in ENDINGS:
                for prefix in ("", "Record. "):
                    response = prefix + text + end
                    nt = len(reader.format(messages([("What is recorded?", response)]), False))
                    choices.setdefault(nt, response)
            options[s, j] = choices
    common = set.intersection(*(set(k) for k in options.values()))
    if not common:
        # Whitespace-only right padding leaves the displayed report text intact and is recorded.
        for (s, j), choices in options.items():
            body = data[s][j].rstrip(".") + "."
            for k in range(1, 33):
                out = body + "\n " * k
                choices.setdefault(
                    len(reader.format(messages([("What is recorded?", out)]), False)), out
                )
        common = set.intersection(*(set(k) for k in options.values()))
    if not common:
        raise RuntimeError(("No matched time lengths", kind, i))
    n = min(common)
    return {s: [options[s, j][n] for j in range(4)] for s in (1, -1, 0)}


def build_history(seq, phrases, version=0):
    seen = {1: 0, -1: 0, 0: 0}
    turns = []
    for s in seq:
        j = seen[s] % 2 if version == 0 else 1 + version
        seen[s] += 1
        turns.append(("What is recorded?", phrases[s][j]))
    return messages(turns)


def run(opts, device):
    model, stage = opts[:2]
    if stage == "evaluate":
        check_lock()
    reader = Subject(model)
    v = read(OUT / "vocabulary.json")
    reader.set_surfaces(v)
    q, a = read(OUT / "anchor_selection.json")["anchors"][0]
    cs = ["chef", "river", "key", "piano", "memory", "dream"]
    targets = list(dict.fromkeys(cs + [v["by_cue"][m][c][0] for c in cs for m in ("qwen", "phi")]))
    ids = (
        [0]
        if stage == "pilot"
        else range(4)
        if stage == "develop"
        else range(4, 6)
        if stage == "validate"
        else range(6, 14)
    )
    if model == "nemo" and stage == "evaluate":
        ids = range(6, 10)
    for kind in ("ordinary", "perspective"):
        for i in ids:
            name = f"{model}_{kind}_{i:02}"
            dest = OUT / "time" / name
            if (dest / "trials.json").exists():
                continue
            start = clock.monotonic()
            phrases = matched_texts(reader, kind, i)
            horizon = 64 if i in (0, 6, 7) else 32
            histories = {}
            trials = []

            def add(label, t, seq, ver=0):
                h = build_history(seq, phrases, ver)
                key = hashlib.sha256(json.dumps(h, ensure_ascii=False).encode()).hexdigest()[:18]
                histories[key] = h
                trials.append(dict(schedule=label, t=t, seq=seq, key=key))

            for label, seq in schedule(horizon).items():
                for t in (1, 4, 8, 12, 16, 32, 64):
                    if t <= len(seq):
                        add(label, t, seq[:t])
            for ver in (1, 2):
                for sign in (-1, 1):
                    add(f"ref{ver}_{sign}", 4, [sign] * 4, ver)
            add("reset", 0, [])
            cached = CACHE / "time" / name
            cached.mkdir(parents=True, exist_ok=True)
            for key, h in histories.items():
                if (cached / (key + ".json")).exists() and (cached / (key + ".npz")).exists():
                    continue
                rec = reader.anchors([h], q, a)[0]
                rows = [reader.prompt(h + messages([(q, a)]), PROMPTS[0].format(c)) for c in cs]
                logp = reader.score(rows, targets, batch_size=6 if len(h) < 65 else 2)[0]
                checkpoint(cached / (key + ".npz"), logp=logp.float())
                put(cached / (key + ".json"), rec)
            keys = list(histories)
            anchors = [read(cached / (key + ".json")) for key in keys]
            for t in trials:
                t["row"] = keys.index(t["key"])
            bytime = {}
            for t in trials:
                if t["schedule"] in (
                    "wash_minus",
                    "wash_plus",
                    "permutation0",
                    "permutation1",
                    "permutation2",
                    "permutation3",
                ):
                    bytime.setdefault(t["t"], set()).add(anchors[t["row"]]["answer_offset"])
            assert all(len(positions) == 1 for positions in bytime.values()), (name, bytime)
            checkpoint(
                dest / "readouts.npz",
                logp=torch.stack([load_arrays(cached / (k + ".npz"))["logp"] for k in keys]),
            )
            put(
                dest / "trials.json",
                dict(
                    model=model,
                    family=i,
                    kind=kind,
                    stage=stage,
                    phrases=phrases,
                    rows=keys,
                    anchors=anchors,
                    trials=trials,
                    cues=cs,
                    targets=targets,
                    offsets_matched=True,
                    seconds=clock.monotonic() - start,
                    peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                ),
            )
            print(name, len(keys), round(clock.monotonic() - start, 1), flush=True)
