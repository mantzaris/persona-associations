"""Secondary dictionary audit with one conditional probability law per distinct native prefix."""

from collections import defaultdict
from transformers import DynamicCache
from .common import *
from .engine import Reader
from .secondary import condition
from .design import assignment
from .registration import check_open


def rank_extra(root, fixed, details, original, native, model):
    candidates = list(
        dict.fromkeys(
            [*fixed, *details["model_specific"].get(model, []), *details["shared_ranking"], *original]
        )
    )[len(fixed) :]
    first = [sorted({s[0] for s in native[w]}) for w in candidates]
    size = max(map(len, first))
    ids = tensor([s + [0] * (size - len(s)) for s in first], torch.long)
    live = tensor([[1] * len(s) + [0] * (size - len(s)) for s in first])
    caps = (root[ids] * live).sum(1)
    tie = sorted(range(len(candidates)), key=lambda i: (len(candidates[i]), candidates[i]))
    ranked = tensor(tie, torch.long)[caps[tie].argsort(descending=True, stable=True)].tolist()
    return (fixed + [candidates[i] for i in ranked])[:128]


def shared_law(model, prompt, cache, root_log, words, native):
    # Every nonempty prefix belongs to precisely one first-token subtree. Group whole
    # subtrees to bound memory without repeating any parent distribution at a batch boundary.
    owner = {}
    trees = defaultdict(set)
    for j, word in enumerate(words):
        for path in native[word]:
            assert path not in owner and model.end not in path
            owner[path] = j
            trees[path[0]].update(path[:i] for i in range(1, len(path) + 1))
    blocks, pending = [], []
    for first, tree in sorted(trees.items()):
        if pending and len(pending) + len(tree) > 192:
            blocks.append(pending)
            pending = []
        pending.extend(sorted(tree, key=lambda s: (len(s), s)))
    if pending:
        blocks.append(pending)
    probabilities = []
    bins_and_owners = []
    n = len(prompt)
    for paths in blocks:
        idx = {s: j for j, s in enumerate(paths)}
        t = len(paths)
        tok = tensor([p[-1] for p in paths], torch.long)
        depth = tensor([len(p) for p in paths], torch.long)
        parent = tensor([idx.get(p[:-1], 0) for p in paths], torch.long)
        visible = torch.zeros(t, n + t, dtype=torch.bool, device=GPU)
        visible[:, :n] = True
        attend = [(j, n + idx[p[:a]]) for j, p in enumerate(paths) for a in range(1, len(p) + 1)]
        ri, ci = zip(*attend)
        visible[tensor(ri, torch.long), tensor(ci, torch.long)] = True
        hidden = model.core(
            input_ids=tok[None],
            attention_mask=model.allowed_mask(visible),
            position_ids=(depth + n - 1)[None],
            past_key_values=DynamicCache(cache.to_legacy_cache()),
            use_cache=True,
        ).last_hidden_state[0]
        model.forward_tokens += t
        node_log = root_log[tok].clone()
        end_log = torch.empty(t, device=GPU, dtype=torch.double)
        for start in range(0, t, 48):
            stop = min(t, start + 48)
            log = model.net.lm_head(hidden[start:stop]).double().log_softmax(-1)
            children = (depth > 1) & (parent >= start) & (parent < stop)
            node_log[children] = log[parent[children] - start, tok[children]]
            end_log[start:stop] = log[:, model.end]
        for d in range(2, max(map(len, paths)) + 1):
            children = depth == d
            node_log[children] = node_log[children] + node_log[parent[children]]
        ends = [j for j, p in enumerate(paths) if p in owner]
        probabilities.append((node_log[ends] + end_log[ends]).exp())
        bins_and_owners.extend(owner[paths[j]] * 32 + paths[j][0] % 32 for j in ends)
    parts = torch.zeros(len(words) * 32, device=GPU, dtype=torch.double)
    parts.scatter_add_(0, tensor(bins_and_owners, torch.long), torch.cat(probabilities))
    parts = parts.reshape(-1, 32)
    bucket = torch.zeros(32, device=GPU, dtype=torch.double).scatter_add_(
        0, model.root_bins, root_log.exp()
    )
    residual = bucket - parts.sum(0)
    assert residual.min() >= -3e-12 and parts.min() >= 0
    assert (parts.sum() + residual.sum() - 1).abs() < 3e-12
    return parts, bucket


def recheck(name, device):
    check_open()
    sub = Reader(name, "bf16" if name == "nemo" else "fp32")
    original = read(PRIOR / "vocabulary.json")["union"]
    panel = read(OUT / "panel.json")
    cues = CFG["extended"]
    all_words = set(original)
    for c in cues:
        det = panel["details"][c]
        all_words.update(panel["words"][c])
        all_words.update(det["shared_ranking"])
        all_words.update(det["model_specific"].get(name, []))
    native = {w: [tuple(s) for s in sub.native(w)] for w in sorted(all_words)}
    for family in families("evaluation", name)[:2]:
        fid = family["id"]
        ai, pr = assignment(family)
        for arm in ("AB", "BA"):
            path = OUT / "dictionary_recheck" / name / (fid + "_" + arm)
            if path.with_suffix(".npz").exists() and path.with_suffix(".json").exists():
                continue
            h, complete, apos, qs, row, canon = condition(sub, family, 0, arm, 8, ai, pr, cues)
            raw_path = OUT / "coverage" / name / path.name
            legacy = (
                load_arrays(raw_path.with_suffix(".npz"))["full"]
                if raw_path.with_suffix(".npz").exists()
                else None
            )
            if legacy is None:
                # Preserve the independently batched attempt, including any invalid law.
                legacy = torch.stack(
                    [
                        torch.cat(
                            [
                                sub.measure(h, complete, apos, [qs[j]], [original[k : k + 24]], group=1)[
                                    "p"
                                ][0]
                                for k in range(0, len(original), 24)
                            ]
                        )
                        for j in (2, 4)
                    ]
                )
            meta = dict(
                family=fid,
                arm=arm,
                model=name,
                cues=cues,
                full_cues=["key", "chef"],
                full_terms=original,
                factual=sub.natural(row, canon),
                device=device,
                words=[],
                budgets=[],
                independent_menu_max_error=[],
                legacy_full_mass=legacy.sum(1).tolist(),
                legacy_gate=bool(legacy.sum(1).max() <= 1 + 2e-5),
                legacy_source="coverage/" + name + "/" + path.name + ".npz"
                if raw_path.with_suffix(".npz").exists()
                else "legacy_full in this file",
                method="one log-softmax per unique native prefix; disjoint root subtrees sharing one root law",
            )
            arrays = {} if raw_path.with_suffix(".npz").exists() else {"legacy_full": legacy}
            full = []
            full_bins = []
            for j, (cue, q) in enumerate(zip(cues, qs)):
                prompt = sub.prompt(h, q)
                logits, _, cache, _ = sub.forward([prompt], use_cache=True)
                root_log = logits[0].double().log_softmax(-1)
                # The ranking path is identical to the preregistered uncached candidate selector.
                ranked_root = sub.forward([prompt])[0][0].double().softmax(-1)
                fixed = panel["words"][cue]
                ordered = rank_extra(ranked_root, fixed, panel["details"][cue], original, native, name)
                words = (
                    list(dict.fromkeys([*ordered, *original])) if cue in meta["full_cues"] else ordered
                )
                parts, bucket = shared_law(sub, prompt, cache, root_log, words, native)
                p = parts.sum(-1)
                trace = []
                for budget in sorted({len(fixed), 16, 32, 64, 128}):
                    mass = float(p[:budget].sum())
                    trace.append([budget, mass])
                    if 1 - mass <= 0.20:
                        break
                meta["budgets"].append(trace)
                meta["words"].append(ordered[:budget])
                arrays[f"c{j}"] = p[:budget]
                arrays[f"parts{j}"] = parts[:budget]
                arrays[f"root{j}"] = bucket
                independently_packed = sub.measure(h, complete, apos, [q], [fixed], group=1)["p"][0]
                meta["independent_menu_max_error"].append(
                    float((p[: len(fixed)] - independently_packed).abs().max())
                )
                if cue in meta["full_cues"]:
                    indices = [words.index(w) for w in original]
                    v = p[indices]
                    rest = bucket - parts[indices].sum(0)
                    assert rest.min() >= -3e-12 and (v.sum() + rest.sum() - 1).abs() < 3e-12
                    full.append(v)
                    full_bins.append(rest)
            arrays.update(full=torch.stack(full), full_bins=torch.stack(full_bins))
            meta["coherent_full_mass"] = arrays["full"].sum(1).tolist()
            meta["legacy_max_edge_difference"] = (legacy - arrays["full"]).abs().amax(1).tolist()
            meta["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
            checkpoint(path.with_suffix(".npz"), **arrays)
            put(path.with_suffix(".json"), meta)
            print(
                name,
                fid,
                arm,
                "old",
                meta["legacy_full_mass"],
                "shared",
                meta["coherent_full_mass"],
                flush=True,
            )
