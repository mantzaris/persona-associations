"""Family-paired schedule checks and equal-information one-step sensitivity on the Ada."""
import csv
import gzip
import json
import time
from collections import defaultdict

import torch

from .analysis import GEN, ci, vector
from .io import ROOT, atomic_json, file_hash, read_rows, write_rows

OUTCOMES = ("Q", "G", "Y")


def paths_by_family(out):
    paths = defaultdict(dict)
    for r in read_rows(out / "trajectories.csv"):
        if r["split"] == "evaluate":
            paths[r["scenario"]].setdefault(r["schedule"], []).append(r)
    for schedules in paths.values():
        for rows in schedules.values():
            rows.sort(key=lambda r: int(r["turn"]))
    return paths


def recall_families(paths, population):
    if population == "supplied":
        return sorted(paths)
    return sorted(f for f, schedules in paths.items()
                  if all(r["natural"] == "True" for rs in schedules.values() for r in rs))


def ending_contrasts(paths, comparisons):
    summaries, pairs = [], []
    for population in ("supplied", "natural"):
        families = recall_families(paths, population)
        for left, right in comparisons:
            for outcome in OUTCOMES:
                differences = []
                for family in families:
                    a = float(paths[family][left][-1][outcome])
                    b = float(paths[family][right][-1][outcome])
                    differences.append(a - b)
                    pairs.append(dict(population=population, scenario=family, outcome=outcome,
                                      left=left, right=right, left_value=a, right_value=b, difference=a-b))
                avg, low, high = ci(differences)
                summaries.append(dict(population=population, outcome=outcome, left=left, right=right,
                                      families=len(families), estimate=avg, low=low, high=high))
    return summaries, pairs


def updated_sign_probability(prior, observation, intercept, slope, sigma):
    log_odds = prior.clamp_min(1e-12).log() - (1-prior).clamp_min(1e-12).log()
    log_odds = log_odds + 2*slope*(observation-intercept)/max(sigma, 1e-5)**2
    return torch.sigmoid(log_odds.clamp(-60, 60))


def discrete_forecast(mode, fit, observations, schedule, include_initial):
    _, parameter, a, b, _, sigma = fit
    prob = torch.full_like(observations[:, 0], 0.5)
    if include_initial:
        prob = updated_sign_probability(prob, observations[:, 0], a, b, sigma)
    prediction = []
    for t, symbol in enumerate(schedule, 1):
        u = {"K": 1., "E": -1., "N": 0.}[symbol]
        retain = parameter if mode == "two_state" else 1-parameter["KEN".index(symbol)]
        prob = retain*prob + (1-retain)*(1+u)/2
        prediction.append(a+b*(2*prob-1))
        prob = updated_sign_probability(prob, observations[:, t], a, b, sigma)
    return torch.stack(prediction, dim=1)


def filter_sensitivity(out, paths):
    registry = json.loads((out/"dynamics_models.json").read_text())["models"]
    rivals = {(r["population"], r["outcome"]): r["competitor"]
              for r in read_rows(out/"dynamics_comparisons.csv")
              if r["horizon"] == "whole" and r["competitor"] != "two_state"}
    forecasts = defaultdict(dict)
    with gzip.open(out/"dynamics_forecasts.csv.gz", "rt") as handle:
        for r in csv.DictReader(handle):
            k = (r["population"], r["outcome"])
            if r["model"] in ("gradual", "two_state", "switch_hmm", rivals.get(k)):
                key = (*k, r["model"], r["scenario"], r["schedule"])
                forecasts[key][int(r["turn"])] = float(r["one_step"])
    summaries, by_family = [], []
    max_replay_error = 0.
    for (population, outcome), selected in rivals.items():
        families = recall_families(paths, population)
        candidates = registry[population+"/"+outcome]["candidates"]
        for rival in dict.fromkeys((selected, "two_state", "switch_hmm")):
            squared = {w: [] for w in ("all_turns", "after_turn_one")}
            for seq in sorted(paths[families[0]]):
                y = vector([[float(r[outcome]) for r in paths[f][seq]] for f in families])
                def original(model):
                    return vector([[forecasts[population, outcome, model, f, seq][t]
                                    for t in range(1, len(seq)+1)] for f in families])
                gradual = original("gradual")
                competitor = original(rival)
                if rival in ("two_state", "switch_hmm"):
                    replay = discrete_forecast(rival, candidates[rival], y, seq, False)
                    max_replay_error = max(max_replay_error, float((replay-competitor).abs().max()))
                    competitor = discrete_forecast(rival, candidates[rival], y, seq, True)
                delta = (y[:, 1:]-competitor).square() - (y[:, 1:]-gradual).square()
                squared["all_turns"].append(delta)
                squared["after_turn_one"].append(delta[:, 1:])
            for window, differences in squared.items():
                gains = torch.cat(differences, dim=1).mean(1)
                avg, low, high = ci(gains)
                common = dict(population=population, outcome=outcome, competitor=rival,
                              selected_on_development=rival==selected, window=window)
                summaries.append(dict(**common, families=len(families), advantage=avg, low=low, high=high))
                by_family.extend(dict(**common, scenario=f, advantage=v) for f, v in zip(families, gains.tolist()))
    if max_replay_error > 1e-9:
        raise ValueError(f"Initial-condition audit disagrees with the frozen filter by {max_replay_error:g}")
    return summaries, by_family, max_replay_error


def ordinary_distances(out):
    by_pair = defaultdict(list)
    for r in read_rows(out/"ordinary_trajectories.csv"):
        by_pair[r["pair"]].append(r)
    rows = []
    for pair, values in sorted(by_pair.items()):
        projected = vector([float(r["projection"]) for r in values if r["projection"]])
        q = vector([float(r["orthogonal"]) for r in values if r["orthogonal"]])
        rows.append(dict(pair=pair, checkpoints=len(values), below_b=int((projected < 0).sum()),
                         above_a=int((projected > 1).sum()), min_projection=float(projected.min()),
                         max_projection=float(projected.max()), median_orthogonal_rms=float(q.quantile(.5)),
                         max_orthogonal_rms=float(q.max()), reference_rms=values[0]["reference_rms"]))
    return rows


def run(out):
    start = time.perf_counter()
    config_file = ROOT/"configs/trajectory_diagnostics.json"
    cfg = json.loads(config_file.read_text())
    GEN.manual_seed(cfg["seed"])
    paths = paths_by_family(out)
    endings, pairs = ending_contrasts(paths, cfg["endings"])
    filters, family_filters, error = filter_sensitivity(out, paths)
    for name, rows in (("matched_endings", endings), ("matched_ending_pairs", pairs),
                       ("temporal_filter_summary", filters), ("temporal_filter_pairs", family_filters),
                       ("ordinary_distances", ordinary_distances(out))):
        write_rows(out/(name+".csv"), rows)
    torch.cuda.synchronize()
    atomic_json(out/"trajectory_diagnostics_receipt.json", dict(
        seconds=time.perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20,
        seed=cfg["seed"], draws=cfg["draws"], config_sha256=file_hash(config_file),
        families=len(paths), filter_replay_max_abs=error,
        population="Held-out families. A natural family must qualify at every checkpoint."))
