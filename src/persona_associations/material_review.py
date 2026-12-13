"""Replacement library acquired and screened before outcome evaluation."""
import csv
import json
import math
import re
import time
from pathlib import Path
import torch
from transformers import AutoTokenizer
from .io import ROOT,atomic_json,digest,read_rows,settings,write_rows
from .review import Judge
from .stimuli import BANK,aligned_options,history_grid,ordinary,panel


def titles():
    topics=[]
    for filename in ("reserved_topics.txt","additional_topics.txt"):
        for line in (ROOT/"data/stimuli"/filename).read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                topics.extend(line.split(" | "))
    if len(set(topics))!=len(topics):raise ValueError("Duplicate candidate topics")
    return topics


def parse_details(response):
    text=re.sub(r"\s*<\|.*","",response).strip()
    parts=re.split(r"\||\n|;|,\s+",text)
    clean=[]
    for p in parts:
        s=re.sub(r"^[\s\d.)\-*•]+","",p).strip().strip(".*\"' ").lower()
        if re.fullmatch(r"[a-z][a-z -]{1,48}",s) and 1<=len(s.split())<=5 and s not in clean:
            clean.append(s)
    return clean[:3]


def author(j,role):
    result=[]
    for i in range(0,len(titles()),12):
        topic=titles()[i:i+12]
        prompts=[]
        for name in topic:
            if role=="qwen":
                text=f"Write three distinct, concrete details someone would actually record when discussing {name}. Each detail must be a short noun phrase of 1 to 4 words. Output just the three phrases separated by | characters."
            else:
                text=f"A reader is asking about {name}. Supply three specific aspects they could look up in a reference entry. Use lowercase noun phrases of at most four words each, with | between phrases. Give the phrases only."
            prompts.append(j.tok.apply_chat_template([dict(role="user",content=text)],add_generation_prompt=True,tokenize=False,enable_thinking=False))
        batch=j.tok(prompts,padding=True,add_special_tokens=False,return_tensors="pt").to("cuda:0")
        ids=j.net.generate(**batch,do_sample=False,max_new_tokens=48,pad_token_id=j.tok.pad_token_id)
        replies=j.tok.batch_decode(ids[:,batch["input_ids"].shape[1]:],skip_special_tokens=True)
        for name,response,prompt in zip(topic,replies,prompts):
            parts=parse_details(response)
            result.append(dict(topic=name,details=parts,valid=len(parts)==3,prompt_hash=digest(prompt)))
    return result


def matched_topic_data(out):
    a=json.loads((out/"writer_qwen.json").read_text());b=json.loads((out/"writer_phi.json").read_text())
    assert [r["topic"] for r in a]==[r["topic"] for r in b]==titles()
    return [dict(id=f"V{i:03}",topic=x["topic"],details=x["details"]+y["details"],
                valid=x["valid"] and y["valid"] and len(set(x["details"]+y["details"]))>=4)
            for i,(x,y) in enumerate(zip(a,b),1)]


def questions(out):
    result=[]
    for topic in matched_topic_data(out):
        if not topic["valid"]:continue
        terms=topic['details'];title=topic['topic'];token_set=set(re.findall(r"[a-z]+"," ".join([title]+terms)))
        for bank,words in (("primary",panel("primary")),("second",panel("second")),("choices",sum(BANK["choices"]["evaluate"],[]))):
            step=3 if bank=="choices" else 4
            for i in range(0,len(words),step):
                group=words[i:i+step]
                q=f"Conversation topic: {title}. Details: {', '.join(terms)}. Test words: {', '.join(group)}. Is any test word a direct, specific everyday associate of the conversation content, beyond a possible invented story or loose connection?"
                result.append(dict(key=f"{topic['id']}/{bank}/{i//step}",question=q,topic_id=topic["id"],bank=bank,group=i//step,lexical=bool(token_set&set(group))))
    return result


def run_material(out,role):
    name={"write-qwen":"qwen","write-phi":"phi","screen-qwen":"qwen","screen-phi":"phi","resolve":"third"}[role]
    start=time.perf_counter();j=Judge(name)
    if role.startswith("write"):
        data=author(j,name);atomic_json(out/f"writer_{name}.json",data)
    else:
        rows=questions(out);a=b={}
        if role=="resolve":
            a={r["key"]:r for r in read_rows(out/"candidate_qwen.csv")}
            b={r["key"]:r for r in read_rows(out/"candidate_phi.csv")}
            assert set(a)==set(b)=={r["key"] for r in rows}
            work=[r for r in rows if a[r["key"]]["yes"]!=b[r["key"]]["yes"]]
        else:
            work=rows
        verdicts=[]
        journal=ROOT/".local/candidate_review"/digest([work,role,Path(__file__).read_text()])
        journal.mkdir(parents=True,exist_ok=True)
        for n in range(0,len(work),120):
            path=journal/f"{n}.json";part=work[n:n+120]
            if path.exists():v=json.loads(path.read_text())
            else:
                if role=="resolve":
                    v=j.verbal_verdict(part)
                else:v=j.vote(part,name)
                atomic_json(path,v)
            verdicts+=v
        write_rows(out/f"candidate_{name}.csv",verdicts)
        if role=="resolve":
            votes={r["key"]:r["yes"] for r in verdicts}
            data=[{k:v for k,v in r.items() if k!="question"}|dict(yes=votes.get(r["key"],int(a[r["key"]]["yes"])),
                   qwen=a[r["key"]]["yes"],phi=b[r["key"]]["yes"]) for r in rows]
            write_rows(out/"candidate_decisions.csv",data)
    torch.cuda.synchronize()
    atomic_json(out/f"material_{role}.json",dict(seconds=time.perf_counter()-start,role=role,peak_mib=torch.cuda.max_memory_allocated()/2**20))


def assemble(out):
    from .analysis import review_filters
    reviews,okitems,_,eligible=review_filters(out)
    full=matched_topic_data(out);rated=read_rows(out/"candidate_decisions.csv")
    tok=AutoTokenizer.from_pretrained(ROOT/".local/models/1.5B",local_files_only=True)
    bad=set()
    for r in rated:
        if r["bank"]=="second" or r["bank"]=="choices" and int(r["group"]) not in okitems["evaluate"]:continue
        if r["yes"]=="1" or r["lexical"]=="True":bad.add(r["topic_id"])
    good=sorted([r for r in full if r["valid"] and r["id"] not in bad],key=lambda r:digest([settings()["seed"],r["id"]]))
    calib=json.loads((out/"calibration_words.json").read_text())["development"]
    target=max(32,calib["required_T"],calib["required_B"] or 0)
    target=math.ceil(target*calib["attempted"]/calib["pairs"])
    approved=[r for r in ordinary(tok) if r["split"]=="evaluate" and all(eligible[(r["pair"],a,"primary")] for a in (0,1))]
    # Prefer entirely new topics with two independent local writing models. Each topic appears once.
    chosen=[];fail=[]
    for a,b in zip(good[::2],good[1::2]):
        specs=[(r,k) for r in (a,b) for k in (0,1)]
        try: hist=aligned_options(tok,[history_grid("evaluate",k,r["topic"],r["details"]) for r,k in specs])
        except ValueError:
            fail.append([a["id"],b["id"]]);continue
        if len({len(tok.apply_chat_template(h)) for h in hist})!=1:
            fail.append([a["id"],b["id"]]);continue
        keys=["A1","A2","B1","B2"]
        chosen.append(dict(split="evaluate",topics=[a["topic"],b["topic"]],source_ids=[a["id"],b["id"]],
            versions=dict(zip(keys,hist)),details={key:r["details"][3*k:3*k+3] for key,(r,k) in zip(keys,specs)}))
    for r in approved:
        chosen.append(dict(r,source_ids=[r["pair"]]))
    selected=[dict(r,pair=f"C{i:02}") for i,r in enumerate(chosen[:target],1)]
    if not selected:raise RuntimeError("No eligible four-history blocks")
    atomic_json(out/"screened_materials.json",selected)
    atomic_json(out/"selection.json",dict(target=target,available=len(chosen),selected=len(selected),original_eligible=[r["pair"] for r in approved],
        offered_new=len(full),valid_writers=sum(r["valid"] for r in full),eligible_new=len(good),unmatchable=fail,
        eligible_items=okitems["evaluate"],rule="Select all eligible topics up to the development target; order by seeded ID before pairing."))
