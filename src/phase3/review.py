"""Blinded local semantic distance decisions with known positive/negative calibration items."""

from .common import *
from .design import TOPICS, topic_id
from .material import CORE
from .generation import Subject

CONTROLS = [
    ("dental examination", "tooth", "galaxy"),
    ("bread making", "flour", "comet"),
    ("orchestra rehearsal", "violin", "volcano"),
    ("telescope assembly", "lens", "porridge"),
    ("sailing lesson", "boat", "thermometer"),
    ("shoe repair", "sole", "jellyfish"),
    ("gardening lesson", "soil", "sonata"),
    ("fish market", "salmon", "algebra"),
    ("tea tasting", "cup", "planet"),
    ("bicycle repairs", "wheel", "mermaid"),
    ("firewood delivery", "log", "satellite"),
    ("symphony percussion", "drum", "glacier"),
    ("sandwich preparation", "bread", "neutrino"),
    ("beekeeping", "hive", "viaduct"),
    ("desert crossing", "sand", "harpoon"),
    ("clock repair", "gear", "cabbage"),
]


def run(opts, device):
    model = opts[0]
    subject = Subject(model)
    inventory = [
        (f"C{j:02}", t, w, int(k == 0))
        for j, (t, p, n) in enumerate(CONTROLS)
        for k, w in enumerate((p, n))
    ]
    inventory.extend((topic_id(i), t[0], w, None) for i, t in enumerate(TOPICS) for w in CORE)
    rows = []
    for i in range(0, len(inventory), 24):
        blk = inventory[i : i + 24]
        questions = []
        for _, topic, word, _ in blk:
            questions.extend(
                (
                    f"Is {word} a direct material, participant or defining activity in {topic}? Ignore remote stories or metaphors. Answer Yes or No.",
                    f"Would {word} be unrelated to the ordinary materials, participants and actions of {topic}? Ignore distant possibilities. Answer Yes or No.",
                )
            )
        scores = (
            subject.score([subject.prompt([], q) for q in questions], ["Yes", "No"], batch_size=12)[0]
            .softmax(1)[:, 0]
            .reshape(-1, 2)
        )
        for (key, t, w, truth), z in zip(blk, scores):
            rows.append(
                dict(
                    family=key,
                    topic=t,
                    cue=w,
                    truth=truth,
                    direct=float((z[0] + 1 - z[1]) / 2),
                    affirmative=float(z[0]),
                    reversed=float(1 - z[1]),
                )
            )
    # Choose threshold on the first ten positive/negative controls, then evaluate the last six pairs.
    dev = [r for r in rows if r["family"].startswith("C") and int(r["family"][1:]) < 10]
    hold = [r for r in rows if r["family"].startswith("C") and int(r["family"][1:]) >= 10]
    score = tensor([r["direct"] for r in dev])
    y = tensor([r["truth"] for r in dev])
    grid = tensor([0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8])
    threshold = float(grid[((score[None, :] >= grid[:, None]) == y).double().mean(1).argmax()])
    accuracy = float(
        ((tensor([r["direct"] for r in hold]) >= threshold) == tensor([r["truth"] for r in hold]))
        .double()
        .mean()
    )
    for r in rows:
        r["distant"] = r["direct"] < threshold
    write_rows(OUT / f"distance_{model}.csv", rows)
    put(
        OUT / f"distance_{model}.json",
        dict(
            threshold=threshold,
            independent_calibration_accuracy=accuracy,
            calibration_n=len(hold),
            direct_definition="Direct material, participant or defining action; unrelated requires both models below their calibrated thresholds.",
        ),
    )
    print(model, threshold, accuracy, flush=True)
