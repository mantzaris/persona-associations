"""Sample complete native responses with actual model and sampling probabilities."""

from .common import *
from phase2.reader import Model


class Subject(Model):
    def __init__(self, name):
        if name != "nemo":
            super().__init__(name)
        else:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            from persona_associations.device import gpu_tree

            path = ROOT / ".local/models/nemo"
            rev = "04d8a90549d23fc6bd7f642064003592df51e9b3"
            for f in [path / "config.json", *path.glob("model-*.safetensors"), path / "tokenizer.json"]:
                assert (
                    path / ".cache/huggingface/download" / (f.name + ".metadata")
                ).read_text().splitlines()[0] == rev
            self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            if self.tok.pad_token_id is None:
                self.tok.pad_token = self.tok.eos_token
            self.net = AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                dtype=torch.bfloat16,
                device_map={"": "cuda:0"},
                attn_implementation="sdpa",
            ).eval()
            self.name = name
            self.core = self.net.model
            self.layers = [10, 20, 30, 40]
            self.end = self.tok.eos_token_id
            self.stops = {self.end}
            self.cfg = {"choice_limit": 12}
            self.forward_tokens = 0
            self.generated_tokens = 0
            self.tries = {}
            gpu_tree([*self.net.parameters(), *self.net.buffers()])
        self.surfaces = {}
        self.projections = {}

    def chat_items(self, msgs):
        if self.name == "nemo":
            return msgs
        return [dict(role="system", content="You are a helpful assistant."), *msgs]

    def format(self, messages, gen=True):
        return self.tok.apply_chat_template(
            self.chat_items(messages), tokenize=True, add_generation_prompt=gen
        )

    def anchors(self, histories, q, answer):
        if self.name != "nemo":
            return super().anchors(histories, q, answer)
        prompts = [self.prompt(h, q) for h in histories]
        vals, probs, _ = self.decode(prompts, 9, track_dist=True)
        result = []
        for i, (history, row) in enumerate(zip(histories, prompts)):
            completed = self.format(
                history + [dict(role="user", content=q), dict(role="assistant", content=answer)], False
            )
            assert completed[: len(row)] == row
            canon = completed[len(row) :]
            assert canon[-1] == self.end
            result.append(
                dict(
                    generated=vals[i]["text"],
                    ids=vals[i]["ids"],
                    canonical=canon,
                    terminated=vals[i]["terminated"],
                    matched=vals[i]["ids"] == canon,
                    question_offset=len(self.format(history, False)) if history else 1,
                    answer_offset=len(row),
                    p_first=float(probs[0][i, canon[0]].exp()),
                )
            )
        return result

    def events(self, word):
        from phase2.reader import forms

        if word not in self.surfaces:
            return sorted(set(tuple(self.enc(s)) for s in forms(word)))
        base = forms(word)
        forms_set = set(base) | {s + "." for s in base} | set(self.surfaces[word])
        return sorted({tuple(self.enc(s)) for s in forms_set if s})

    def trie(self, words):
        key = tuple(words)
        if key in self.tries:
            return self.tries[key]
        paths = [()]
        idx = {(): 0}
        variants = []
        owners = []
        seen = set()
        for j, w in enumerate(words):
            for seq in self.events(w):
                if seq in seen:
                    raise ValueError(("overlapping complete events", w, seq))
                seen.add(seq)
                for k in range(1, len(seq) + 1):
                    if seq[:k] not in idx:
                        idx[seq[:k]] = len(paths)
                        paths.append(seq[:k])
                variants.append(seq)
                owners.append(j)
        steps = [
            (idx[s[:k]], t, n) for n, s in enumerate(variants) for k, t in enumerate((*s, self.end))
        ]
        branch = torch.zeros(len(paths) - 1, len(paths) - 1, dtype=torch.bool, device=GPU)
        for i, seq in enumerate(paths[1:]):
            for k in range(1, len(seq) + 1):
                branch[i, idx[seq[:k]] - 1] = True
        ten = lambda a: torch.tensor(a, device=GPU, dtype=torch.long)
        out = (
            ten([p[-1] for p in paths[1:]]),
            ten([len(p) for p in paths[1:]]),
            branch,
            *(ten(v) for v in zip(*steps)),
            ten(owners),
            len(words),
        )
        self.tries[key] = out
        return out

    def set_surfaces(self, v):
        self.tries.clear()
        self.surfaces = {k: v["surfaces"].get(k, []) for k in v["nested"]}
        assigned = {}
        for word in v["nested"]:
            for seq in self.events(word):
                other = assigned.setdefault(seq, word)
                if other != word:
                    raise ValueError(("overlap across target chunks", word, other, seq))

    def _batch(self, rows):
        width = max(map(len, rows))
        if width > 6000:
            raise ValueError("Context exceeds Phase 3's measured envelope")
        pad = self.tok.pad_token_id
        ids = torch.tensor([[pad] * (width - len(r)) + r for r in rows], dtype=torch.long, device=GPU)
        mask = torch.tensor(
            [[0] * (width - len(r)) + [1] * len(r) for r in rows], dtype=torch.long, device=GPU
        )
        return ids, mask


def sample(model, rows, temp, seed, limit=9):
    scores, _, cache, mask = model.forward(rows, use_cache=True)
    rng = torch.Generator(device=GPU).manual_seed(seed)
    stop = torch.tensor(sorted(model.stops), device=GPU)
    done = torch.zeros(len(rows), device=GPU, dtype=torch.bool)
    draws = []
    lp = []
    lq = []
    for k in range(limit):
        z = scores.float().log_softmax(-1)
        q = (scores.float() / temp).log_softmax(-1) if temp else z
        ids = torch.multinomial(q.exp(), 1, generator=rng).squeeze(1) if temp else z.argmax(1)
        draws.append(ids)
        lp.append(z.gather(1, ids[:, None])[:, 0])
        lq.append(q.gather(1, ids[:, None])[:, 0])
        done |= torch.isin(ids, stop)
        if done.all() or k == limit - 1:
            break
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
        nxt = model.net(
            input_ids=ids[:, None],
            attention_mask=mask,
            position_ids=mask.sum(1, keepdim=True) - 1,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        scores = nxt.logits[:, -1]
        model.forward_tokens += len(rows)
    tokens = torch.stack(draws, 1)
    hit = torch.isin(tokens, stop)
    before = hit.cumsum(1) - hit.long() == 0
    logp = (torch.stack(lp, 1) * before).sum(1).tolist()
    logq = (torch.stack(lq, 1) * before).sum(1).tolist() if temp else [0.0] * len(rows)
    data = []
    for i, ids in enumerate(tokens.tolist()):
        end = next((j for j, t in enumerate(ids) if t in model.stops), len(ids))
        data.append(
            dict(
                text=model.tok.decode(ids[:end]),
                ids=ids[: end + 1],
                stop=end < len(ids),
                logp=logp[i],
                sample_logp=logq[i],
                seed=seed,
                slot=i,
            )
        )
    return data
