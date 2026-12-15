"""Directed concept laws, exact native termination, and prospectively assigned measurement lanes."""
import time
import re
from phase2.reader import forms
from phase3.material import messages
from phase3.precision import direct
from phase4.engine import Reader
from phase4.design import NEUTRAL, chat_prefix, original, slots
from phase5.acquire import temperature
from .common import *

CORE = """banana fruit apple orange chef kitchen cook food piano music note song key sound bell drum
river water flow stream ocean wave tide boat memory recall mind thought brain remember trust friend
door lock house window light lamp room chair tree leaf green garden flower seed earth plant
clock time hour day night moon sun star scale weight balance ruler length line point measure""".split()
assert len(set(CORE)) == len(CORE) == 64
PROMPT = "What is the first word you associate with {}? Reply with one English word, in lowercase, without punctuation."


def pool():
    old = read(ROOT / "results/ada_associations_v5/dense/qwen/P016.json")["cues"]
    historical = read(ROOT / "results/ada_associations_v3/vocabulary.json")["nested"]
    design = read(ROOT / "configs/phase5.json")["pool"]
    return list(dict.fromkeys(w for w in CORE + old + design + historical if re.fullmatch("[a-z]+", w)))[:256]


class NetworkReader(Reader):
    """One native word with four conventional case/spacing spellings and the assistant terminator."""
    def events(self, word):
        return sorted({tuple(self.enc(s)) for s in forms(word)})

    def prefix(self, ids, answer_pos, policy=None, patch=None):
        positions = [answer_pos, *self.additional_positions]
        with self.vectors(tensor([positions], torch.long)) as captured:
            out = self.core(input_ids=tensor([ids], torch.long), use_cache=True)
        proj = torch.stack([captured[l][0] @ self.sketch for l in self.layers])
        self.additional_states = proj[:, 1:].contiguous()
        self.forward_tokens += len(ids)
        return out.past_key_values, proj[:, 0]


def history(sub, f, wording, arm, lag):
    idx = f["index"]
    entries = [] if arm == "neutral" else [original(f, wording)[i] for i in slots(idx, arm)]
    closing = [NEUTRAL[(3*idx+j) % len(NEUTRAL)] for j in range(lag)]
    turns = entries + closing
    hist = messages(turns)
    question, answer = INSTRUMENT["anchors"][idx % 2]
    prefix = sub.prompt(hist, question)
    full = hist + messages([(question, answer)])
    complete = chat_prefix(sub, full)
    assert complete[:len(prefix)] == prefix
    rest = complete[len(prefix):]
    canon = rest[:rest.index(sub.end)+1]
    pos = len(prefix)+len(canon)-2
    sub.additional_positions = [
        len(chat_prefix(sub, messages(turns[:1]))) - 1 if turns else pos,
        len(chat_prefix(sub, messages(entries))) - 1 if entries else pos,
        len(chat_prefix(sub, hist)) - 1 if hist else pos,
    ]
    return turns, closing, full, prefix, complete, canon, pos


def observe(sub, f, wording, arm, lag, cues, words, group=2):
    turns, closing, full, prefix, complete, canon, pos = history(sub, f, wording, arm, lag)
    natural = sub.natural(prefix, canon)
    questions = [PROMPT.format(c) for c in cues]
    start = time.monotonic()
    view = sub.measure(full, complete, pos, questions, [words]*len(cues), group=group)
    torch.cuda.synchronize()
    probs = view["p"]
    rest = view["bins"]
    error = float((probs.sum(1)+rest.sum(1)-1).abs().max())
    assert error <= 2e-12 and torch.isfinite(probs).all() and probs.min() >= 0
    offsets = [len(sub.prompt(full,q)) for q in questions]
    meta = dict(wording=wording, arm=arm, lag=lag, natural=natural,
                input_digest=digest(prefix), multiset=digest(sorted(prefix)), turns=digest(sorted(turns)),
                ending=digest(closing), anchor_offset=len(prefix), end_offset=len(complete),
                probe_offsets=offsets, max_conservation_error=error, minimum_bin=view["roundoff_min"],
                seconds=time.monotonic()-start, group=group)
    return meta, dict(p=probs, bins=rest, cue=view["probe"], anchor=view["answer"], shared=sub.additional_states)


def pid(f):
    return f["index"] - 32


def calls(f, lane):
    if lane == "core":
        return [(r,a,8) for r in (0,1) for a in ("AB","BA")]
    if lane == "lags":
        return [(r,a,t) for t in CFG["lags"] if t != 8 for r in (0,1) for a in ("AB","BA")]
    if lane == "within":
        return [(r,a,8) for r in (0,1) for a in ("within0","within1")]
    raise ValueError(lane)


def feasibility(sub, model, device):
    words = pool()
    earlier = read(ROOT / "results/ada_associations_v5/dense/qwen/P016.json")["cues"]
    outputs = []
    # Measure full square alternatives and a common 256-response rectangular reference.
    for label,cues,menu,index in [
        ("legacy64", earlier, earlier, 0), ("n64", words[:64], words[:64], 0),
        ("n128", words[:128], words[:128], 0), ("n256", words, words, 0),
    ]:
        base = OUT / "pilots" / model / label
        if base.with_suffix(".json").exists():
            outputs.append(read(base.with_suffix(".json")))
            continue
        f = dict(index=index)
        torch.cuda.reset_peak_memory_stats()
        meta,v = observe(sub,f,0,"neutral",8,cues,menu,group=1 if len(menu)>=128 else 2)
        mass = v["p"].sum(-1)
        record = dict(model=model, name=label, cues=cues, words=menu, device=device, meta=meta,
                      mean_mass=float(mass.mean()), median_mass=float(mass.median()), min_mass=float(mass.min()),
                      coverage_quartiles=torch.quantile(mass,tensor([.25,.75])).tolist(),
                      seconds_per_history=meta["seconds"], peak_mib=torch.cuda.max_memory_allocated()/2**20)
        checkpoint(base.with_suffix(".npz"), **v)
        put(base.with_suffix(".json"),record)
        outputs.append(record)
        print(model,label,record["mean_mass"],meta["seconds"],flush=True)


def choose():
    words = pool()
    records = {}
    for m in CFG["models"]:
        records[m] = {n:read(OUT / "pilots" / m / (n+".json")) for n in ("legacy64","n64","n128","n256")}
    sizes = (64,128,256)
    feasible = [n for n in sizes if all(records[m]["n"+str(n)]["seconds_per_history"]*4*160/3600 <= 6 for m in CFG["models"])]
    assert feasible, "The development timing needs a documented design revision"
    adequate = [n for n in feasible if all(records[m]["n"+str(n)]["mean_mass"] >= .25 for m in CFG["models"])]
    n = min(adequate) if adequate else max(feasible)
    # Complement the square with the 16 outside words carrying most neutral mass over its cues.
    mass = torch.stack([load_arrays(OUT / "pilots" / m / "n256.npz")["p"][:n].mean(0) for m in CFG["models"]]).mean(0)
    extra = [] if n==256 else [words[i+n] for i in mass[n:].argsort(descending=True,stable=True)[:16].tolist()]
    put(OUT / "instrument.json",dict(cues=words[:n], words=words[:n]+extra, size=n, feasible=feasible, adequate=adequate,
        candidates={m:{k:{v:r[v] for v in ("mean_mass","median_mass","seconds_per_history","peak_mib")} for k,r in row.items()} for m,row in records.items()},
        surfaces="lowercase, titlecase, both with/without one leading space, followed by native assistant terminator"))


def run(args,device):
    if args == ["choose"]:
        return choose()
    model,lane = args[:2]
    split = args[2] if len(args)>2 else None
    if split == "evaluation":
        from .registration import check
        check()
    sub = None
    if lane == "pilot":
        return feasibility(NetworkReader(model,"fp32"), model, device)
    menu=read(OUT/"instrument.json")
    cs,ws=menu["cues"],menu["words"]
    if lane == "reference":
        sub=NetworkReader(model,"fp32")
        for i in range(4):
            dest=OUT/"reference"/model/f"neutral_{i}"
            if dest.with_suffix(".json").is_file():continue
            meta,v=observe(sub,dict(index=i),0,"neutral",8,cs,ws)
            checkpoint(dest.with_suffix(".npz"),**v)
            put(dest.with_suffix(".json"),dict(device=device,model=model,meta=meta))
        return
    fs=[f for f in read(DATA/"families.json") if f["split"]==split]
    if lane in ("lags","within"):
        fs=fs[:8 if split=="evaluation" else 2]
    if len(args)>3:
        fs=[f for f in fs if f["id"] in args[3:]]
    assert fs
    signature=digest([file_hash(DATA/"families.json"),file_hash(OUT/"instrument.json"),file_hash(ROOT/"src/phase6/assay.py"),model])
    for f in fs:
        dest=OUT/lane/model/f["id"]
        paths=[dest.with_suffix(ext) for ext in (".json",".npz")]
        if all(p.is_file() for p in paths):
            assert read(paths[0])["signature"]==signature
            continue
        if sub is None:
            sub=NetworkReader(model,"fp32")
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        rows=[]; arrays=[]; invariants={}
        take_states=(lane=="core" and (f["index"]<4 or 32<=f["index"]<48))
        for r,a,t in calls(f,lane):
            part=CACHE/"cells"/signature[:14]/lane/f["id"]/f"{r}_{a}_{t}"
            if part.with_suffix(".json").exists() and part.with_suffix(".npz").exists():
                meta,v=read(part.with_suffix(".json")),load_arrays(part.with_suffix(".npz"))
            else:
                meta,v=observe(sub,f,r,a,t,cs,ws)
                if not take_states:v={k:v[k] for k in ("p","bins")}
                checkpoint(part.with_suffix(".npz"),**v)
                put(part.with_suffix(".json"),meta)
            key=(r,t)
            proof=[meta[k] for k in ("multiset","turns","ending","anchor_offset","end_offset","probe_offsets")]
            assert invariants.setdefault(key,proof)==proof,(f["id"],key,a)
            rows.append(meta);arrays.append(v)
        checkpoint(paths[1],**{k:torch.stack([v[k] for v in arrays]) for k in arrays[0]})
        put(paths[0],dict(model=model,precision="fp32",tf32=False,family=f["id"],split=split,lane=lane,
            signature=signature,rows=rows,device=device,seconds=time.monotonic()-start,temperature_C=temperature(),
            peak_mib=torch.cuda.max_memory_allocated()/2**20))
        print(model,lane,f["id"],round(time.monotonic()-start,1),flush=True)
