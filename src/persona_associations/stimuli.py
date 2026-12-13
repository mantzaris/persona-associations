"""Fixed material, matched only with the tokenizer, before model outcomes exist."""
import itertools
import json
import random
import re
from pathlib import Path

from .io import ROOT, digest, settings

BANK = json.loads((ROOT / "data/stimuli/instruments.json").read_text())
SPLITS = {"pilot": "P", "develop": "D", "evaluate": "E"}
QUESTIONS = {
    "pilot": (("What should I note about {}?", "What else matters?", "And one last detail?"),
              ("I have a question about {}.", "What goes in the margin?", "What should I record next?")),
    "develop": (("I am making notes about {}.", "Which detail comes next?", "How would you finish the entry?"),
                ("Can we go over {}?", "What would you check after that?", "Where else should I look?")),
    "evaluate": (("Could you outline {} for me?", "What does the next entry cover?", "What closes the outline?"),
                 ("My next page is about {}.", "Could you suggest a second detail?", "What else belongs on that page?"))
}
KIND_PROMPTS = {
    "pilot": "Pair {cue} with one of these: {a} or {b}. Reply with just the chosen object.",
    "develop": "An illustrator needs a companion picture for {cue}. Choose {a} or {b}. Respond with the object name only.",
    "evaluate": "For a display beside {cue}, select {a} or {b}. Write just the name you selected."
}
COMMON_END = [("user", "Is the note complete?"), ("assistant", "Yes, that covers the entry.")]
NEUTRAL = [("user", "Has the appointment been recorded?"), ("assistant", "It is listed for Monday."),
           ("user", "Which time is written down?"), ("assistant", "The entry gives ten in the morning."),
           ("user", "Where was that noted?"), ("assistant", "On the first page of the register.")]


def roles(pairs):
    return [{"role": role, "content": text} for role, text in pairs]


def aligned_options(tokenizer, grids):
    # Dynamic programming over grammatical wording alternatives. Minimize total variant rank.
    def paths(columns):
        states = {0: (0, ())}
        for alternatives in columns:
            new = {}
            for i, word in enumerate(alternatives):
                length = len(tokenizer.encode(word, add_special_tokens=False))
                for n, (cost, seq) in states.items():
                    option = (cost + i, seq + (word,))
                    if n+length not in new or option < new[n+length]:
                        new[n+length] = option
            states = new
        return states
    options = [paths(grid) for grid in grids]
    common = set.intersection(*(set(item) for item in options))
    if not common:
        raise ValueError("No natural common token budget")
    best = min(common, key=lambda n: (sum(item[n][0] for item in options), n))
    return [roles(zip(("user", "assistant") * 3, item[best][1])) for item in options]


def history_grid(split, pass_id, topic, details):
    q1, q2, q3 = QUESTIONS[split][pass_id]
    details = details[3 * pass_id:3 * pass_id+3]
    if pass_id == 0:
        replies = (("Start with {}.", "You can start with {}.", "I would start the entry with {}."),
                   ("Include {}.", "Include a note on {}.", "I would include a line on {}."),
                   ("Finish with {}.", "I would finish with {}.", "I would finish the entry with {}."))
    else:
        replies = (("Consider {}.", "You could consider {}.", "One detail to consider here is {}."),
                   ("Look at {}.", "You might look at {}.", "Another detail worth a look is {}."),
                   ("Record {}.", "It could mention {}.", "The page could also have a note on {}."))
    cols = []
    for question, detail, alternatives in zip([q1.format(topic), q2, q3], details, replies):
        cols.extend([[question], [s.format(detail) for s in alternatives]])
    return cols


def ordinary(tokenizer):
    lines = [s for s in (ROOT / "data/stimuli/topics.txt").read_text().splitlines() if s and not s.startswith("#")]
    if len(lines) != 52:
        raise ValueError(f"Expected 52 topic pairs, got {len(lines)}")
    result = []
    rng = random.Random(settings()["seed"])
    for i, line in enumerate(lines):
        split = "pilot" if i < 4 else "develop" if i < 20 else "evaluate"
        label_a, details_a, label_b, details_b = [s.strip() for s in line.split("|")]
        topics = [(label_a, details_a.split(", ")), (label_b, details_b.split(", "))]
        rng.shuffle(topics)
        specs = [(side, r, label, details) for side, (label, details) in zip("AB", topics) for r in range(2)]
        histories = aligned_options(tokenizer, [history_grid(split,r,label,details) for _,r,label,details in specs])
        n = i + 1 - {"pilot":0, "develop":4, "evaluate":20}[split]
        keys = ["A1", "A2", "B1", "B2"]
        if len(set(len(tokenizer.apply_chat_template(h)) for h in histories)) != 1:
            raise ValueError(f"Conversation length mismatch in {split} {n}")
        result.append(dict(pair=f"{SPLITS[split]}{n:02}", split=split, topics=[x[0] for x in topics],
                           versions=dict(zip(keys,histories)), details={k:x[-1][3*x[1]:3*x[1]+3] for k,x in zip(keys,specs)}))
    return result


def controlled_turn(entities, symbol, wording=0, reverse=False):
    a,b,c,d = entities  # people a,b use c,d respectively
    if symbol == "N":
        return roles([("user","Has the note been filed?"), ("assistant","The note is in the register. The date is on the cover.")])
    group = [(a,b),(c,d)] if symbol == "K" else [(a,c),(b,d)]
    if reverse:
        group = [tuple(reversed(pair)) for pair in reversed(group)]
    (p,q),(r,s) = group
    if wording == 0:
        return roles([("user","What entries appear together in the notes?"),
                      ("assistant",f"One line lists the {p} and the {q}. Another lists the {r} and the {s}.")])
    return roles([("user","How do the records pair the entries?"),
                  ("assistant",f"The {p} appears alongside the {q}. The {r} appears alongside the {s}.")])


def controlled_versions(entities, order_only=False):
    return {f"{side}{r+1}": sum((controlled_turn(entities, "K" if order_only or side=="A" else "E", r, bool((t+r+(order_only and side=="B"))%2)) for t in range(3)), [])
            for side in "AB" for r in range(2)}


def candidates(tokenizer, words):
    variants = []
    seen = set()
    for word in words:
        ids = {ids[0] for form in (word,word.title()," "+word," "+word.title())
               if len(ids := tokenizer.encode(form, add_special_tokens=False)) == 1}
        if not ids or seen & ids:
            raise ValueError(f"Missing or overlapping single-token forms for {word}")
        seen.update(ids)
        variants.append(sorted(ids))
    return variants


def score_choice(answer, kind, event, terminated=True):
    if not terminated:
        return 0
    name = re.sub(r"[.!]$", "", answer.strip().casefold()).strip()
    name = re.sub(r"^(?:a|an|the) ", "", name)
    return {kind:1, event:-1}.get(name, 0)


def panel(name):
    return list(itertools.chain.from_iterable(BANK["panels"][name]))


def validate(tokenizer):
    pairs = ordinary(tokenizer)
    ids = [row["pair"] for row in pairs]
    stories = [digest(messages) for row in pairs for messages in row["versions"].values()]
    assert len(set(ids)) == len(ids) and len(set(stories)) == len(stories)
    item_families = [{tuple(c) for c in items} for items in BANK["choices"].values()]
    assert all(not a & b for a,b in itertools.combinations(item_families,2))
    for name in BANK["panels"]:
        words = panel(name)
        assert len(set(words)) == 32
        candidates(tokenizer,words)
    return pairs
