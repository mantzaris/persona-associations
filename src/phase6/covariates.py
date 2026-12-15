"""Lexical provenance, partial role associations and transfer across the two frozen architectures."""

import re
from .graph import *
from .statistics import estimate
from .network_stats import roles, correlation, cosine_rows
from .inference import evaluate


def lexical(device):
    words = read(OUT / "instrument.json")["cues"]
    index = {w: i for i, w in enumerate(words)}
    files = INSTRUMENT["source_hashes"]
    counts = []
    for name, expected in files.items():
        path = ROOT / ".local/phase4/public_domain" / (name + ".txt")
        assert file_hash(path) == expected
        tokens = [index.get(t, len(words)) for t in re.findall("[a-z]+", path.read_text().lower())]
        counts.append(torch.bincount(tensor(tokens, torch.long), minlength=len(words) + 1))
    table = torch.stack(counts)
    total = table.sum(0)
    put(
        OUT / "features/lexical.json",
        dict(
            words=words,
            source_sha256=files,
            book_order=list(files),
            counts=table.tolist(),
            per_million=(1e6 * total[:-1].double() / total.sum()).tolist(),
            definition="Lowercase ASCII word tokens in the four archived public-domain books. Final column counts every other token.",
        ),
    )


def predict(ref, fit, source, target, key):
    method, mode = key.split(".")
    sg, tg = gains(ref["a"], ref["parts"], mode)
    x = (
        source_prediction(source, ref["W_" + method], sg, tg, method == "marginal")
        * fit["scales"][key]
    )
    result = measurements(x, target)
    result["accuracy"] = accuracy(result["margin"], fit["floors"][key])
    return x, result


def model(m):
    other = "phi" if m == "qwen" else "qwen"
    fs, p, ok = load_cohort(m, "evaluation")
    of, alt, ok_alt = load_cohort(other, "evaluation")
    assert [x["id"] for x in fs] == [x["id"] for x in of]
    joint = ok & ok_alt
    ref, ref_alt = (load_arrays(OUT / "calibration" / (s + ".npz")) for s in (m, other))
    fit, fit_alt = (read(OUT / "calibration" / (s + ".json")) for s in (m, other))
    a = ref["a"]
    n = len(a)
    parts = ref["parts"]
    assert torch.equal(parts, ref_alt["parts"])
    source, target, d = boundary(p, parts)
    source_alt, _, da = boundary(alt, parts)
    key = fit["choices"]["graph"]
    k2 = fit_alt["choices"]["graph"]
    pred, own = predict(ref, fit, source, target, key)
    _, foreign = predict(ref_alt, fit_alt, source, target, k2)
    _, direct = predict(ref_alt, fit_alt, source_alt, target, k2)
    transfer = {
        name: {
            k: estimate(v[joint])
            for k, v in obj.items()
            if k in ("accuracy", "mse", "cosine", "margin")
        }
        for name, obj in (
            ("own", own),
            ("other_operator", foreign),
            ("other_source_and_operator", direct),
        )
    }
    transfer.update(
        common_n=int(joint.sum()),
        foreign_minus_own=estimate((foreign["accuracy"] - own["accuracy"])[joint]),
        cross_behavior_cosine=estimate(cosine_rows(d[:, 0], da[:, 1])[joint]),
        reference_partition_ari=float(adjusted_rand(ref["comm"], ref_alt["comm"])),
    )
    actual = roles(a, ref["comm"])
    alternate = roles(ref_alt["a"], ref_alt["comm"])
    transfer["reference_role_correlations"] = {
        k: float(correlation(v, alternate[k])) for k, v in actual.items()
    }
    # Every cue is a target once in each complementary pair. Collect per-cue prediction errors.
    per = torch.zeros(len(fs), n, device=GPU, dtype=torch.double)
    for j, (_, t) in enumerate(parts):
        per[:, t] += (pred[:, :, j] - target[:, :, j]).square().mean((1, 3))
    per /= len(parts) / 2
    y = {
        "sensitivity": d.abs().mean((1, 3)),
        "rewrite_agreement": correlation(d[:, 0], d[:, 1]),
        "signed_contribution": (d[:, 0] * d[:, 1]).sum(-1),
        "held_prediction_mse": per,
    }
    txt = load_arrays(OUT / "features/text.npz")
    ids = [f["index"] for f in fs]
    book = tensor(read(OUT / "features/lexical.json")["per_million"])
    static = torch.stack(
        [
            actual["in_strength"].log1p(),
            actual["out_strength"],
            actual["entropy"],
            a.sum(1),
            a.diag(),
            book.log1p(),
            (txt["emb"] @ txt["emb"].T).mean(1),
        ],
        1,
    )
    dynamic = torch.stack([txt["similarity"][ids], txt["literal"][ids].double()], -1)
    conf = torch.cat([static.expand(len(fs), -1, -1), dynamic], -1)
    conf = (conf - conf.mean(1, keepdim=True)) / conf.std(1, keepdim=True).clamp_min(1e-10)
    conf = torch.cat([torch.ones_like(conf[..., :1]), conf], -1)
    inv = torch.linalg.pinv(conf, rtol=1e-10)

    def residual(v):
        z = v[..., None]
        return (z - conf @ (inv @ z)).squeeze(-1)

    partial = {}
    for name in ("participation", "betweenness", "pagerank", "clustering", "reciprocity"):
        r = residual(actual[name].expand(len(fs), -1))
        partial[name] = {k: estimate(correlation(r, residual(v))[ok]) for k, v in y.items()}
    nested = {}
    for size in (64, 128, 256):
        pp = load_arrays(OUT / "pilots" / m / ("n" + str(size) + ".npz"))["p"]
        nested[str(size)] = dict(
            common_cues_all_columns=float(pp[:64].sum(1).mean()),
            common_cues_first64_columns=float(pp[:64, :64].sum(1).mean()),
        )
    z = p[..., :n].reshape(len(fs), 2, 2, n, n)
    stability = estimate((z[:, :, 0].argmax(-1) == z[:, :, 1].argmax(-1)).double().mean((1, 2))[ok])
    # Observed finite-alphabet bound on independent sampled named law noise at each cue.
    sampling_noise = (a * (1 - a)).sum(-1) / 64
    noise_associations = {k: float(correlation(v, sampling_noise)) for k, v in actual.items()}
    return dict(
        transfer=transfer,
        partial_role=partial,
        matched_cue_coverage=nested,
        top_named_stability=stability,
        sampling_variance_associations=noise_associations,
        adjustment=[
            "incoming strength",
            "outgoing strength",
            "entropy with tail",
            "coverage",
            "self probability",
            "four-book log frequency",
            "mean semantic similarity",
            "family topic similarity",
            "literal mention",
        ],
        definition="Partial correlations residualize both variables on the same within-family cue covariates. Sampling variance is the exact named multinomial trace at 64 draws.",
    )


def run(args, device):
    if args == ["lexical"]:
        return lexical(device)
    put(OUT / "covariates.json", {m: model(m) for m in CFG["models"]})
