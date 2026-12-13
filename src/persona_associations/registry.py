"""Host-only release audit of experimental denominators, provenance and resource use."""
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median

from .io import ROOT, atomic_json, digest, file_hash, read_rows, write_rows


def load(path):
    return json.loads(path.read_text())


def release_manifest(out):
    protocol=load(out/"protocol.json")
    if digest({k:v for k,v in protocol.items() if k!="digest"})!=protocol["digest"]:
        raise ValueError("Registration digest mismatch")
    from .release import host_measurement_digest
    if host_measurement_digest()!=protocol["measurement_digest"]:
        raise ValueError("Model, stimulus or measurement source differs from registration")
    claims=load(out/"claims.json")
    retention=read_rows(out/"retention.csv")
    effects=read_rows(out/"pair_effects.csv")
    identity=("stage","model","arm","pair","anchor","panel")
    key=lambda r:tuple(r[k] for k in identity)
    if len({key(r) for r in retention})!=len(retention):raise ValueError("Duplicate base block")
    supplied=[key(r) for r in effects if r["population"]=="supplied"]
    natural=[key(r) for r in effects if r["population"]=="natural"]
    if Counter(supplied)!=Counter(map(key,retention)):raise ValueError("Incomplete supplied-answer census")
    if Counter(natural)!=Counter(key(r) for r in retention if r["reason"]=="matched"):
        raise ValueError("Natural population differs from registered match outcomes")
    groups=defaultdict(list)
    for r in retention:groups[(r["stage"],r["model"])].append(r)
    census=[]
    for f in sorted(out.glob("index_*.json")):
        i=load(f); name,size=i["stage"],i["model"];rows=groups[(name,size)]
        if len(rows)!=len(i["units"]):raise ValueError("Indexed stages and measurement totals disagree")
        if name in ("evaluate","replicate","controls","second") and i["protocol_digest"]!=protocol["digest"]:
            raise ValueError("Wrong held-out registration")
        census.append(dict(stage=name,model=size,blocks=len(rows),matched=sum(r["reason"]=="matched" for r in rows),
              exclusions=dict(Counter(r["reason"] for r in rows if r["reason"]!="matched")),revision=i["revision"]))
    for name,model,expected in [("evaluate","7B",2*protocol["attempted_pairs"]),("replicate","1.5B",2*protocol["attempted_pairs"]),
        ("second","7B",2*min(8,protocol["attempted_pairs"])+1),("controls","7B",50)]:
        if len(groups[name,model])!=expected:raise ValueError(f"Missing planned {name} units")
    timing_audit=load(out/"trajectory_diagnostics_receipt.json")
    if timing_audit["config_sha256"]!=file_hash(ROOT/"configs/trajectory_diagnostics.json"):
        raise ValueError("Temporal sensitivity definitions changed")
    trajectories=read_rows(out/"trajectories.csv")
    paths=defaultdict(list)
    for r in trajectories:paths[(r["split"],r["scenario"],r["schedule"])].append(int(r["turn"]))
    for (_,_,schedule),turns in paths.items():
        if sorted(turns)!=list(range(len(schedule)+1)):raise ValueError("Incomplete trajectory")
    n_family={split:len({fam for sp,fam,_ in paths if sp==split}) for split in ("develop","evaluate")}
    if n_family!={"develop":4,"evaluate":12}:raise ValueError("Wrong trajectory family census")
    expected={s for _,_,s in paths}
    if len(expected)!=35 or any({s for sp,f,s in paths if sp==split and f==family}!=expected for split,family,_ in paths):
        raise ValueError("A trajectory family is missing a registered schedule")
    measured=load(out/"dynamics_receipt.json")
    if measured["trajectory_rows"]!=len(trajectories) or measured["unique_controlled"]!=1074:
        raise ValueError("Controlled trajectory census differs from the tokenizer census")
    ordinary=read_rows(out/"ordinary_trajectories.csv")
    ordinary_prefixes={(r["pair"],r["schedule"][:int(r["turn"])]) for r in ordinary}
    timings=defaultdict(list)
    for r in read_rows(out/"resources.csv"):timings[(r["stage"],r["model"])].append(r)
    activity=[]
    for (stage,model),rs in sorted(timings.items()):
        seconds=[float(r["seconds"]) for r in rs];total=sum(seconds);tokens=sum(int(r["forward_tokens"]) for r in rs)
        activity.append(dict(stage=stage,model=model,blocks=len(rs),seconds=total,p50_seconds=median(seconds),
            p90_seconds=sorted(seconds)[max(0,math.ceil(.9*len(seconds))-1)],forward_tokens=tokens,
            forward_tokens_per_second=tokens/total if total else None,blocks_per_hour=3600*len(rs)/total if total else None,
            peak_allocated_mib=max(float(r["allocated_mib"]) for r in rs),peak_reserved_mib=max(float(r["reserved_mib"]) for r in rs),
            local_mib=sum(int(r["local_bytes"]) for r in rs)/2**20))
    write_rows(out/"actual_workload.csv",activity)
    readout=load(out/"intervention_gate.json")
    expected_graphics=read_rows(out/"figure_sources.csv")
    for r in expected_graphics:
        if not (ROOT/r["figure"]).is_file():raise ValueError("Missing registered figure "+r["figure"])
        for source in r["data"].split(", "):
            if not (out/source).is_file():raise ValueError("Missing figure data "+source)
    hashes={}
    for name,value in protocol["files"].items():
        path=next(p for p in (out/name,ROOT/name,ROOT/"configs"/name,ROOT/"src/persona_associations"/name) if p.is_file())
        hashes[name]=file_hash(path)==value
    if not all(hashes.values()):
        raise ValueError("Registered input changed: "+", ".join(k for k,v in hashes.items() if not v))
    atomic_json(out/"manifest.json",dict(study=protocol["study"],protocol_digest=protocol["digest"],
        registered_code_commit=protocol["code_commit"],registered_measurement_digest=protocol["measurement_digest"],registered_file_hash_matches=hashes,
        device=load(out/"device.json"),models=protocol["config"]["models"],reviewers=protocol["config"]["reviewers"],
        census=census,trajectory_families=n_family,distinct_schedules=len({k[2] for k in paths}),
        unique_controlled_prefixes=load(out/"dynamics_receipt.json")["unique_controlled"],
        distinct_ordinary_pair_prefixes=len(ordinary_prefixes),ordinary_checkpoints=len(ordinary),
        hypotheses=claims["hypotheses"],intervention=readout,figures=len(expected_graphics),
        measured_worker_hours=claims["resources_hours"],peak_allocated_mib=claims["peak_mib"],
        release="Compact measurements and vector figures. Full token streams, reduced tensor checkpoints and weights can be regenerated locally."))
