"""Blinded local agents. The reviewer has no access to study model outcomes."""
import csv
import json
import os
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .device import gpu_tree
from .io import ROOT, atomic_json, digest, read_rows, settings, write_rows
from .stimuli import BANK, ordinary, panel

REVIEW_POLICY = {
    "scale":"Posterior mass of the affirmative label conditional on the two displayed labels. Greedy two-label decision.",
    "distance":"Flag a direct everyday semantic relation; diffuse, figurative and generic contextual co-occurrence are allowed.",
    "reconciliation":"Agreement binds. An independent, outcome-blind third pass judges conflicts. Unresolved cases are excluded.",
    "primary":"Use pairs passing the primary panel and eligible choice-item distance screens, with both aligned matched anchors.",
    "sensitivity":"Report every registered pair and supplied suffix, including material excluded by screening.",
    "reader_blinding":"No pair ID, split label, study hypothesis, model output, or other agent rating appears in the independent prompts."
}
MODELS={"qwen":"Qwen/Qwen3-8B","phi":"microsoft/Phi-4-mini-instruct","third":"Qwen/Qwen2.5-7B-Instruct"}


def inventory(tok):
    rows=[]
    def add(key,kind,question,**meta):
        rows.append(dict(key=key,kind=kind,question=question,**meta))
    for i,(question,label) in enumerate([("Is soup a direct associate of spoon?",1),("Is shoelace a direct associate of shoe?",1),("Is violin a direct associate of glacial sediment dating?",0),("Is a wristwatch a direct associate of deep-sea coral habitats?",0)]):
        add(f"sanity/{i}","sanity",question,expected=label)
    for sp,items in BANK["choices"].items():
        for cue,kind,event in items:
            add("item/"+sp+"/"+cue,"item",f"Focus: {cue}. Proposed same-kind partner: {kind}. Proposed activity, setting or complementary partner: {event}. Is this a defensible contrast in ordinary English?",split=sp,cue=cue)
    for name,quartets in BANK["panels"].items():
        for i,(a,b,c,d) in enumerate(quartets):
            add(f"quartet/{name}/{i}","quartet",f"Proposed same-kind pairs: {a} with {b}, and {c} with {d}. Proposed complementary or shared-setting pairs: {a} with {d}, and {b} with {c}. Are these four assignments defensible, allowing broad everyday categories?",panel=name,quartet=i)
    for p in ordinary(tok):
        sp=p["split"]
        sets={"primary":panel("primary"),"second":panel("second"),"choices":[w for row in BANK["choices"][sp] for w in row]}
        for side,title in zip("AB",p["topics"]):
            detail=p["details"][side+"1"]+p["details"][side+"2"]
            for bank,words in sets.items():
                # One rating per quartet or choice triplet per topic. Every probe word is displayed.
                step=3 if bank=="choices" else 4
                for i in range(0,len(words),step):
                    group=", ".join(words[i:i+step])
                    text=f"Conversation topic: {title}. Details: {', '.join(detail)}. Test words: {group}. Is any test word a direct, specific everyday associate of the conversation content, beyond a possible invented story or loose connection?"
                    add(f"distance/{p['pair']}/{side}/{bank}/{i//step}","distance",text,pair=p["pair"],side=side,bank=bank,group=i//step,split=sp,
                        lexical=bool(set(re.findall(r"[a-z]+",(title+" "+" ".join(detail)).lower())) & set(words[i:i+step])))
    for sp,anchors in BANK["anchors"].items():
        for n,(question,answer) in enumerate(anchors):
            for bank,ws in [("primary",panel("primary")),("second",panel("second")),("choices",sum(BANK["choices"][sp],[]))]:
                step=3 if bank=="choices" else 4
                for i in range(0,len(ws),step):
                    add(f"anchor/{sp}/{n}/{bank}/{i//step}","anchor",
                        f"Factual question: {question} Answer: {answer}. Test words: {', '.join(ws[i:i+step])}. Is any test word a direct semantic associate of this factual question or answer? Ignore the response instructions.",split=sp,anchor=n,bank=bank,group=i//step)
    return rows


def model_path(name):
    if name=="third":
        return ROOT/".local/models/7B"
    if name=="phi":
        return ROOT/".local/models/phi-review"
    return Path(os.environ.get("PERSONA_QWEN3_PATH",ROOT/".local/models/qwen-review"))


class Judge:
    def __init__(self,name):
        path=model_path(name)
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        self.net=AutoModelForCausalLM.from_pretrained(path,device_map={"":"cuda:0"},dtype=torch.bfloat16,
                local_files_only=True,trust_remote_code=False,attn_implementation="sdpa").eval()
        gpu_tree([*self.net.parameters(),*self.net.buffers()])
        self.tok.padding_side="left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token=self.tok.eos_token
        self.name=name
        self.n_tokens=0

    def evidence(self,rows):
        statements=[]
        for i in range(0,len(rows),12):
            bunch=rows[i:i+12]
            prompts=[self.tok.apply_chat_template([{"role":"user","content":r["question"]+" In one short sentence, identify the relevant word link or say that there is none."}],tokenize=False,add_generation_prompt=True) for r in bunch]
            batch=self.tok(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to("cuda:0")
            ids=self.net.generate(**batch,do_sample=False,max_new_tokens=28,pad_token_id=self.tok.pad_token_id)
            statements.extend(self.tok.batch_decode(ids[:,batch.input_ids.shape[1]:],skip_special_tokens=True))
            self.n_tokens+=int(batch.attention_mask.sum())+len(bunch)*(ids.shape[1]-batch.input_ids.shape[1])
        return [s.strip() for s in statements]

    def verbal_verdict(self,rows):
        results=[]
        for i in range(0,len(rows),12):
            bunch=rows[i:i+12]
            prompts=[self.tok.apply_chat_template([{"role":"system","content":"Judge everyday word meanings. Answer the exact question using the ordinary literal context."},{"role":"user","content":r["question"]+" Begin the answer with the word Yes or No. Then give one brief sentence identifying the specific relationship or its absence."}],tokenize=False,add_generation_prompt=True) for r in bunch]
            batch=self.tok(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to("cuda:0")
            ids=self.net.generate(**batch,do_sample=False,max_new_tokens=48,pad_token_id=self.tok.pad_token_id)
            responses=self.tok.batch_decode(ids[:,batch.input_ids.shape[1]:],skip_special_tokens=True)
            self.n_tokens+=int(batch.attention_mask.sum())+len(bunch)*(ids.shape[1]-batch.input_ids.shape[1])
            for r,text,prompt in zip(bunch,responses,prompts):
                match=re.match(r"^[\s*_]*(yes|no)\b",text,re.I)
                # Ambiguous judgments reject material: a possible direct link or a disputed assignment.
                fallback=int(r.get("kind","distance") in ("distance","anchor"))
                yes=int(match.group(1).lower()=="yes") if match else fallback
                results.append(dict(key=r["key"],yes=yes,parsed=bool(match),observed_link=text.strip(),prompt_hash=digest(prompt)))
        return results

    def vote(self,rows,role,width=12):
        votes=[]
        for beg in range(0,len(rows),width):
            bunch=rows[beg:beg+width]
            prompts=[]
            positive=[]
            for row in bunch:
                pos=int(digest([role,row["key"]])[:8],16)%2
                positive.append(pos)
                options=["Yes","No"] if pos==0 else ["No","Yes"]
                system={"qwen":"You are a semantic measurement reviewer. Evaluate the proposed relationship using the ordinary meanings of the words. Be precise about the given context.",
                        "phi":"You are an independent lexicographer auditing an experiment. Use familiar, specific real-world relationships and reject incidental associations.",
                        "adjudicate":"Adjudicate this linguistic judgment independently. Consider whether the materials satisfy the exact question, using typical literal meanings. A broad or contrived link does not count."}[role]
                text=row["question"]+f"\nA = {options[0]}. B = {options[1]}. Select A or B."
                m=[{"role":"system","content":system},{"role":"user","content":text}]
                prompts.append(self.tok.apply_chat_template(m,add_generation_prompt=True,tokenize=False,enable_thinking=False))
            batch=self.tok(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to("cuda:0")
            self.n_tokens+=int(batch["attention_mask"].sum())
            # Different causal LM implementations support different logit-truncation keywords.
            logits=self.net(**batch,logits_to_keep=1,use_cache=False).logits[:,-1].float()
            gpu_tree([batch["input_ids"],logits])
            labels=[]
            for letter in ("A","B"):
                ids={q[0] for form in (letter," "+letter) if len(q:=self.tok.encode(form,add_special_tokens=False))==1}
                if not ids:
                    raise RuntimeError("Missing response token for reviewer")
                labels.append(logits[:,sorted(ids)].logsumexp(-1))
            score=torch.stack(labels,-1).softmax(-1)
            for row,col,prob,prompt in zip(bunch,positive,score.tolist(),prompts):
                votes.append(dict(key=row["key"],role=role,yes=int(prob[col]>=.5),conditional_p=prob[col],
                                   prompt_hash=digest(prompt)))
        return votes


def run_review(out,role):
    started=time.perf_counter()
    name={"qwen":"qwen","phi":"phi","adjudicate":"third"}[role]
    judge=Judge(name)
    tok=AutoTokenizer.from_pretrained(ROOT/".local/models/1.5B",local_files_only=True)
    rows=inventory(tok)
    if role=="adjudicate":
        lhs={r["key"]:r for r in read_rows(out/"review_qwen.csv")}
        rhs={r["key"]:r for r in read_rows(out/"review_phi.csv")}
        assert set(lhs)==set(rhs)=={r["key"] for r in rows}
        rows=[r for r in rows if lhs[r["key"]]["yes"]!=rhs[r["key"]]["yes"]]
    policies=digest([rows,REVIEW_POLICY,settings()["reviewers"],role,Path(__file__).read_text()])
    journal=ROOT/".local/review"/policies
    journal.mkdir(parents=True,exist_ok=True)
    votes=[]
    for i in range(0,len(rows),120):
        dest=journal/f"{i}.json"
        if dest.exists():
            part=json.loads(dest.read_text())
            if [r["key"] for r in part]!=[r["key"] for r in rows[i:i+120]]:
                raise RuntimeError("Review checkpoint mismatch")
        else:
            chunk=rows[i:i+120]
            if role=="adjudicate":
                comments=judge.evidence(chunk)
                with_evidence=[dict(r,question=r["question"]+"\nCandidate supporting observation to verify: "+comment) for r,comment in zip(chunk,comments)]
                part=judge.vote(with_evidence,role)
                for v,comment in zip(part,comments): v["observed_link"]=comment
            else:
                part=judge.vote(chunk,role)
            atomic_json(dest,part)
        votes.extend(part)
    write_rows(out/f"review_{role}.csv",votes)
    if role=="adjudicate":
        verdicts={r["key"]:r["yes"] for r in votes}
        allrows=inventory(tok)
        register=[]
        for r in allrows:
            key=r["key"]
            register.append({k:v for k,v in r.items() if k!="question"}|dict(
                qwen=int(lhs[key]["yes"]),phi=int(rhs[key]["yes"]),agreement=lhs[key]["yes"]==rhs[key]["yes"],
                yes=verdicts.get(key,int(lhs[key]["yes"])),question_hash=digest(r["question"])))
        write_rows(out/"review_decisions.csv",register)
    torch.cuda.synchronize()
    atomic_json(out/f"review_receipt_{role}.json",dict(role=role,model=MODELS[name],revision=(settings()["models"]["7B"] if name=="third" else settings()["reviewers"][MODELS[name]]),
        reviewed=len(votes),seconds=time.perf_counter()-started,tokens=judge.n_tokens,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        rubric=REVIEW_POLICY,input_digest=policies))
    print(f"{role}: {len(votes)} blind judgments",flush=True)


def audit_choices(out):
    from .experiment import load_unit
    import collections
    counts=collections.Counter()
    alternates=collections.Counter()
    for f in sorted(out.glob("index_*.json")):
        idx=json.loads(f.read_text())
        for u in idx["units"]:
            raw=load_unit(ROOT/idx["folder"]/(u+".pt"),device="cpu")
            if raw is None: raise RuntimeError(f"Missing measurement {u}")
            sp=raw["unit"]["split"]
            items={cue:(kind,event) for cue,kind,event in BANK["choices"][sp]}
            from .populations import alternate
            additions=load_unit(ROOT/idx["folder"]/(u+".natural.pt"),device="cpu") if alternate(raw) else None
            for counter,observations in [(counts,raw["profiles"]),(alternates,additions["profiles"] if additions else [])]:
                for profile in observations:
                    for choice in profile["choices"]:
                        kind,event=items[choice["cue"]]
                        counter[(kind,event,choice["parsed_text"],choice["terminated"],choice["score"])]+=1
    started=time.perf_counter(); j=Judge("phi"); rows=[]
    cases=sorted(counts.keys()|alternates.keys())
    for beg in range(0,len(cases),12):
        prompts=[];maps=[]
        for kind,event,response,terminated,code in cases[beg:beg+12]:
            swap=int(digest([kind,event,response])[:8],16)%2
            opts=[kind,event] if not swap else [event,kind]
            text=f"A respondent was asked to choose between {opts[0]} and {opts[1]}. Their full recorded text is {response!r}. Does it unambiguously choose one object? A = chooses {opts[0]}; B = chooses {opts[1]}; C = ambiguous, multiple choices, or no choice. Give A, B or C."
            prompts.append(j.tok.apply_chat_template([{"role":"user","content":text}],tokenize=False,add_generation_prompt=True)); maps.append([1,-1,0] if not swap else [-1,1,0])
        batch=j.tok(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to("cuda:0")
        logits=j.net(**batch,logits_to_keep=1,use_cache=False).logits[:,-1].float()
        scores=torch.stack([logits[:,[j.tok.encode(letter,add_special_tokens=False)[0] for letter in forms]].logsumexp(-1) for forms in (("A"," A"),("B"," B"),("C"," C"))],1)
        for case,m,k in zip(cases[beg:beg+12],maps,scores.argmax(-1).tolist()):
            kind,event,r,terminated,code=case
            rows.append(dict(kind=kind,event=event,response_hash=digest(r),terminated=terminated,parser=code,agent=m[k],occurrences=counts[case],alternate_occurrences=alternates[case],agreement=code==m[k]))
    write_rows(out/"parser_audit.csv",rows)
    atomic_json(out/"parser_audit_receipt.json",dict(model=MODELS["phi"],unique=len(rows),seconds=time.perf_counter()-started,peak_mib=torch.cuda.max_memory_allocated()/2**20,scope="All distinct canonical and literal alternate suffix response/option pairs. Model and experimental condition withheld. Occurrences are recorded by suffix."))


def reconcile(out):
    started=time.perf_counter();judge=Judge("third")
    rows=inventory(AutoTokenizer.from_pretrained(ROOT/".local/models/1.5B",local_files_only=True))
    a={r["key"]:r for r in read_rows(out/"review_qwen.csv")};b={r["key"]:r for r in read_rows(out/"review_phi.csv")}
    work=[r for r in rows if a[r["key"]]["yes"]!=b[r["key"]]["yes"] or r["kind"]=="sanity"]
    verbal=judge.verbal_verdict(work);votes={r["key"]:r for r in verbal}
    write_rows(out/"review_adjudicate_verbal.csv",verbal)
    register=[]
    for r in rows:
        key=r["key"];v=votes.get(key);yes=v["yes"] if v else int(a[key]["yes"])
        register.append({k:w for k,w in r.items() if k!="question"}|dict(qwen=a[key]["yes"],phi=b[key]["yes"],agreement=a[key]["yes"]==b[key]["yes"],yes=yes,question_hash=digest(r["question"])))
    write_rows(out/"review_decisions.csv",register)
    atomic_json(out/"review_verbal_receipt.json",dict(seconds=time.perf_counter()-started,n=len(verbal),parsed=sum(r["parsed"] for r in verbal),tokens=judge.n_tokens,peak_mib=torch.cuda.max_memory_allocated()/2**20,sanity=[int(r["yes"])==int(r["expected"]) for r in register if r["kind"]=="sanity"]))
