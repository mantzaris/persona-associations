"""Independent probe wording, post-cue position, and decode-batch checks."""
import json
import time

import torch
from .experiment import load_unit
from .graphs import cross_effect,geometry,offdiag,rank_corr,residual
from .io import ROOT,atomic_json,write_rows
from .model import Reader,association_prompt
from .populations import natural_view,LABELS
from .stimuli import BANK,KIND_PROMPTS,panel,score_choice
from .wordnet import measure_words


class AlternativeReader(Reader):
    def probe(self,history,text,carrier=False):
        if text.startswith("What is the first word you associate with ") and text.endswith("? Reply with one word."):
            cue=text[len("What is the first word you associate with "):].split("?")[0]
            text=f"Name one word that comes to mind when you hear {cue}. Give only the word."
        return super().probe(history,text,carrier)


def direct_word_scores(reader,history,words):
    """Use full-prefix teacher forcing for each literal word, with no KV reuse."""
    prompts=[Reader.probe(reader,history,association_prompt(w)) for w in words]
    cells=[]
    for cue,prefix in enumerate(prompts):
        for target,word in enumerate(words):
            for form in (word,word.title()," "+word," "+word.title()):
                spelling=reader.tok.encode(form,add_special_tokens=False)
                cells.append((cue,target,prefix+spelling,spelling+[reader.end]))
    result=torch.full((len(words),len(words),4),-torch.inf,device="cuda:0",dtype=torch.double)
    for beg in range(0,len(cells),8):
        chunk=cells[beg:beg+8];ids,mask=reader._batch([c[2] for c in chunk])
        pos=(mask.cumsum(1)-1).clamp_min(0)
        hidden=reader.core(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False).last_hidden_state
        picked=torch.cat([hidden[j,-len(row[3]):] for j,row in enumerate(chunk)])
        next_ids=torch.tensor([v for row in chunk for v in row[3]],device=ids.device)
        scores=reader.net.lm_head(picked).float()
        terms=scores.gather(1,next_ids[:,None]).squeeze(1)-scores.logsumexp(1)
        for j,(row,part) in enumerate(zip(chunk,terms.split([len(c[3]) for c in chunk]))):
            result[row[0],row[1],(beg+j)%4]=part.double().sum()
        reader.forward_tokens+=sum(len(c[2]) for c in chunk)
    return result.logsumexp(-1)


def run(out):
    lock=json.loads((out/"protocol.json").read_text());start=time.perf_counter();reader=AlternativeReader("7B")
    index=json.loads((out/"index_evaluate_7B.json").read_text());ids=[r["pair"] for r in json.loads((out/"screened_materials.json").read_text())[:8]]
    bank=panel("primary");mask=offdiag(32);tri=torch.triu(mask,1);data=[];decode=[];boundary=0
    for name in ids:
        path=ROOT/index["folder"]/(f"ordinary_{name}_0_primary.pt");raw=load_unit(path);u=raw["unit"]
        nv=natural_view(raw,path)
        for pop,answer in ([("supplied",u["answer"])] if nv is None else [("natural_and_supplied",u["answer"])] if nv[2]==u["answer"] else [("supplied",u["answer"]),("natural",nv[2])]):
            suffix="natural" if pop=="natural" else "supplied"
            locked=load_unit(path.with_name(path.stem+".words."+suffix+".pt"))["logp"][:,:4,:4].double()
            direct=[];logs=[];g1=[];g2=[]
            for j,k in enumerate(LABELS):
                history=u["versions"][k]+[dict(role="user",content=u["question"]),dict(role="assistant",content=answer)]
                direct.append(direct_word_scores(reader,history,bank[:4]))
                logs.append(measure_words(reader,history,bank))
                for suffix,dest in (("",g1),(" is",g2)):
                    probes=[reader.probe(history,"The term on the page is "+w+suffix,True) for w in bank]
                    h=torch.cat([reader.forward(probes[i:i+16],(21,),logits=False)[1][21] for i in (0,16)])
                    dest.append(geometry(h)[0])
                if name==ids[0] and k=="A1":
                    # Verify canonical token paths at the actual serialized assistant boundary.
                    prompt=reader.probe(history,association_prompt(bank[0]));raw_text=reader.tok.decode(prompt)
                    for word in bank:
                        for form in (word,word.title()," "+word," "+word.title()):
                            computed=reader.tok.encode(raw_text+form+"<|im_end|>",add_special_tokens=False)
                            assert computed==prompt+reader.tok.encode(form,add_special_tokens=False)+[reader.end]
                            boundary+=1
                if j==0:
                    items=BANK["choices"]["evaluate"];qs=[(c,k0,e,order,KIND_PROMPTS["evaluate"].format(cue=c,a=(k0,e)[order],b=(e,k0)[order])) for c,k0,e in items for order in (0,1)]
                    for c,k0,e,order,p in qs:
                        result=reader.decode([reader.probe(history,p)],reader.cfg["choice_limit"])[0][0]
                        matching=next(v for v in (nv[0] if pop=="natural" else raw["profiles"])[0]["choices"] if v["cue"]==c and v["order"]==order)
                        score=score_choice(result["text"],k0,e,result["terminated"])
                        decode.append(dict(pair=name,population=pop,cue=c,order=order,singleton=score,batch=matching["score"],same_text=result["text"]==matching["parsed_text"],same_score=score==matching["score"]))
            r=residual(torch.stack(logs));g=torch.stack(g1);after=torch.stack(g2);rd=r[:2]-r[2:];rs=(rd+rd.transpose(-1,-2))/2
            def correspondence(x):return float(rank_corr((x[:2]-x[2:])[:,tri],rs.flip(0)[:,tri]).mean())
            uncached=torch.stack(direct);small_mask=offdiag(4)
            data.append(dict(pair=name,population=pop,direct_T=float(cross_effect(residual(uncached),small_mask)),
                     cached_T_same_nodes=float(cross_effect(residual(locked),small_mask)),
                     direct_mean_abs_log_diff=float((uncached-locked).abs().mean()),direct_max_abs_log_diff=float((uncached-locked).abs().max()),
                     paraphrase_T=float(cross_effect(r,mask)),alternate_carrier_T=float(cross_effect(g,tri)),
                     postcue_T=float(cross_effect(after,tri)),alternate_rho=correspondence(g),postcue_rho=correspondence(after)))
        print("probe robustness",name,flush=True)
    write_rows(out/"robustness_blocks.csv",data);write_rows(out/"decode_sensitivity.csv",decode)
    # Independent algebraic least-squares check with all non-self edges.
    m=8;torch.manual_seed(804);l=torch.randn(m,m,dtype=torch.double,device="cuda:0");mk=offdiag(m);ri,ci=mk.nonzero(as_tuple=True)
    design=torch.cat([torch.ones(len(ri),1,device=l.device),torch.nn.functional.one_hot(ri,m)[:,:-1],torch.nn.functional.one_hot(ci,m)[:,:-1]],1).double()
    beta=torch.linalg.lstsq(design,l[mk].unsqueeze(1)).solution
    err=float(((l[mk]-design@beta[:,0])-residual(l)[mk]).abs().max());assert err<1e-10
    rho=torch.linspace(0,.99,100,dtype=torch.double,device=l.device);z=rho*0;p=z+.5;eq=0.
    for u in (1.,1.,-1.,0.,-1.,1.,0.):
        z=rho*z+(1-rho)*u;p=rho*p+(1-rho)*(1+u)/2;eq=max(eq,float((z-(2*p-1)).abs().max()))
    assert eq<1e-12
    atomic_json(out/"robustness_receipt.json",dict(seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,
          forward_tokens=reader.forward_tokens,forms_checked=boundary,least_squares_max=err,markov_mean_max=eq,
          singleton_trials=len(decode),singleton_text_agreement=sum(r["same_text"] for r in decode),singleton_score_agreement=sum(r["same_score"] for r in decode)))
