"""Greedy decoding and independent, fully replayed ChatML branches."""
import contextlib
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from .device import gpu_tree
from .graphs import association, geometry, quartet, rank_corr
from .io import ROOT, digest, settings
from .stimuli import BANK, KIND_PROMPTS, candidates, score_choice

GPU = torch.device("cuda:0")


class Reader:
    def __init__(self,size,model_root=None):
        self.cfg=settings()
        path=(Path(model_root) if model_root else ROOT/".local/models")/size
        meta=path/".cache/huggingface/download/config.json.metadata"
        if not meta.exists() or meta.read_text().splitlines()[0]!=self.cfg["models"][size]:
            raise RuntimeError("Expected pinned Hugging Face download metadata")
        for file in path.glob("*.safetensors"):
            if (meta.parent/(file.name+".metadata")).read_text().splitlines()[0]!=self.cfg["models"][size]:
                raise RuntimeError(f"Unexpected weight revision: {file.name}")
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.net=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                    device_map={"":"cuda:0"},attn_implementation="sdpa").eval()
        self.size=size
        self.core=self.net.model
        assert len(self.core.layers)==28 and self.net.config.hidden_size=={"1.5B":1536,"7B":3584}[size]
        assert self.net.config.num_key_value_heads=={"1.5B":2,"7B":4}[size]
        gpu_tree([*self.net.parameters(),*self.net.buffers()])
        self.end=self.tok.convert_tokens_to_ids("<|im_end|>")
        self.stops=set(self.net.generation_config.eos_token_id)
        self.layers=self.cfg["layers"]
        self.forward_tokens=0
        self.generated_tokens=0

    def format(self,messages,gen=False):
        return self.tok.apply_chat_template([{"role":"system","content":self.cfg["system"]},*messages],
                      tokenize=True, add_generation_prompt=gen)

    def _batch(self,rows):
        n=max(map(len,rows))
        if n+self.cfg["choice_limit"]>2048:
            raise ValueError("Context envelope exceeded")
        pad=self.tok.pad_token_id
        ids=torch.tensor([[pad]*(n-len(row))+row for row in rows],device=GPU)
        mask=torch.tensor([[0]*(n-len(row))+[1]*len(row) for row in rows],device=GPU)
        return ids,mask

    @contextlib.contextmanager
    def capture(self,layers):
        data={}
        handles=[]
        def take(key):
            def hook(module, inputs, output):
                tensor=output[0] if isinstance(output,tuple) else output
                gpu_tree([tensor])
                data[key]=tensor[:,-1,:].float().clone()
            return hook
        for layer in layers:
            module=self.core.embed_tokens if layer==0 else self.core.layers[layer-1]
            handles.append(module.register_forward_hook(take(layer)))
        try:
            yield data
        finally:
            for handle in handles:
                handle.remove()

    def forward(self,rows,layers=(),use_cache=False,logits=True):
        ids,mask=self._batch(rows)
        positions=(mask.cumsum(1)-1).clamp_min(0)
        with self.capture(layers) as captured:
            out=self.core(input_ids=ids,attention_mask=mask,position_ids=positions,use_cache=use_cache)
        self.forward_tokens+=sum(map(len,rows))
        scores=self.net.lm_head(out.last_hidden_state[:,-1]).float() if logits else None
        gpu_tree([ids,mask,out.last_hidden_state]+([scores] if logits else []))
        return scores,captured,out.past_key_values,mask

    def decode(self,rows,limit,layers=(),track_dist=False):
        scores,h,cache,mask=self.forward(rows,layers,use_cache=True)
        gpu_tree(t for layer in cache.layers for t in (layer.keys,layer.values))
        tokens,probs=[],[]
        done=torch.zeros(len(rows),dtype=torch.bool,device=GPU)
        for step in range(limit):
            picked=scores.argmax(-1)
            tokens.append(picked)
            if track_dist:
                probs.append(scores.double().log_softmax(-1))
            done|=torch.isin(picked,torch.tensor(sorted(self.stops),device=GPU))
            if done.all() or step+1==limit:
                break
            step_mask=torch.ones_like(mask[:,:1])
            mask=torch.cat((mask,step_mask),1)
            out=self.net(input_ids=picked[:,None],attention_mask=mask,position_ids=mask.sum(1,keepdim=True)-1,
                         past_key_values=cache,use_cache=True,logits_to_keep=1)
            scores=out.logits[:,-1].float()
            self.forward_tokens+=len(rows)
        all_ids=torch.stack(tokens,1).tolist()
        result=[]
        for ids in all_ids:
            end=next((k for k,v in enumerate(ids) if v in self.stops),None)
            kept=ids if end is None else ids[:end+1]
            self.generated_tokens+=len(kept)
            result.append(dict(ids=kept,text=self.tok.decode(kept if end is None else kept[:-1]),terminated=end is not None))
        return result,probs,h

    def anchor(self,histories,question,correct):
        messages=[h+[{"role":"user","content":question}] for h in histories]
        prompts=[self.format(m,True) for m in messages]
        outputs,lp,pre=self.decode(prompts,self.cfg["anchor_limit"],(21,),True)
        canonical=self.tok.encode(correct,add_special_tokens=False)+[self.end]
        completed=[m+[{"role":"assistant","content":correct}] for m in messages]
        lengths=[len(row) for row in prompts]
        question_positions=[len(self.format(h)) if h else 0 for h in histories]
        exact=[o["ids"]==canonical for o in outputs]
        reason=match_reason(outputs,canonical,lengths,question_positions)
        features=[]
        for i,(row,choice) in enumerate(zip(prompts,outputs)):
            steps=[]
            for step,token in enumerate(choice["ids"]):
                v=lp[step][i]
                top=v.topk(2).values.exp()
                steps.append(dict(id=token,p=v[token].exp().item(),margin=(top[0]-top[1]).item(),
                                  entropy=-(v.exp()*v).sum().item()))
            features.append(steps)
            finished=self.format(completed[i])
            if finished[:len(row)+len(canonical)]!=row+canonical:
                raise AssertionError("Canonical chat reconstruction mismatch")
        divergences=[]
        for k,logp in enumerate(lp):
            valid=[j for j,o in enumerate(outputs) if len(o["ids"])>k]
            pairs=[(a,b) for a in valid for b in valid if a<b and outputs[a]["ids"][:k]==outputs[b]["ids"][:k]]
            divergences.append({f"{a}-{b}": float(self.log_js(logp[a],logp[b])) for a,b in pairs})
        after=[p+canonical[:-1] for p in prompts]
        _,end_h,_,_=self.forward(after,(21,),logits=False)
        return completed,dict(outputs=outputs,canonical=canonical,correct=exact,reason=reason,lengths=lengths,
                  question_positions=question_positions,steps=features,js=divergences,
                  pre=pre[21],post=end_h[21],prompt_hashes=[digest(x) for x in prompts])

    @staticmethod
    def log_js(p,q):
        m=torch.logaddexp(p,q)-0.6931471805599453
        return ((p.exp()*(p-m)).sum()+(q.exp()*(q-m)).sum())/2

    def probe(self,history,text,carrier=False):
        ids=self.format(history+[{"role":"user","content":text}],gen=not carrier)
        prefix=self.format(history)
        if ids[:len(prefix)]!=prefix:
            raise AssertionError("Probe did not fork from the canonical turn")
        if carrier:
            assert ids[-2]==self.end
            ids=ids[:-2]  # remove turn terminator and its newline after the cue
        return ids

    def measure(self,history,words,items,split,extra=False):
        variants=candidates(self.tok,words)
        width=self.cfg["batch"]
        logps,hidden,choices=[],[],[]
        carriers=[self.probe(history,"The word under consideration is "+w,True) for w in words]
        associations=[self.probe(history,association_prompt(w)) for w in words]
        for beg in range(0,len(words),width):
            sl=slice(beg,beg+width)
            _,caps,_,_=self.forward(carriers[sl],self.layers,logits=False)
            hidden.append(torch.stack([caps[l] for l in self.layers]))
            logits,_,_,_=self.forward(associations[sl])
            lp=logits.double().log_softmax(-1)
            logps.append(torch.stack([lp[:,ids].logsumexp(-1) for ids in variants],-1))
        logs=torch.cat(logps)
        h=torch.cat(hidden,1)
        g,scale,centroid,cos=geometry(h)
        r,p,mass=association(logs)
        orders=[(cue,kind,event,order) for cue,kind,event in items for order in (0,1)]
        questions=[KIND_PROMPTS[split].format(cue=cue,a=(kind,event)[order],b=(event,kind)[order])
                      for cue,kind,event,order in orders]
        for beg in range(0,len(orders),width):
            ids=[self.probe(history,s) for s in questions[beg:beg+width]]
            out,_,_=self.decode(ids,self.cfg["choice_limit"])
            for (cue,kind,event,order),o in zip(orders[beg:beg+width],out):
                choices.append(dict(cue=cue,order=order,score=score_choice(o["text"],kind,event,o["terminated"]),
                                    parsed_text=o["text"],terminated=o["terminated"]))
        result=dict(logp=logs.float(),g=g.float(),scale=scale.float(),center=centroid.float(),
                    cos=cos.float(),choices=choices,q=quartet(r),gq=quartet(g),
                    probe_digest=digest([carriers,associations,questions]))
        if extra:
            other=[self.probe(history,"The term on the page is "+w,True) for w in words]
            alt=torch.cat([self.forward(other[i:i+width],(21,),logits=False)[1][21] for i in range(0,len(words),width)])
            result["alternate_g21"]=geometry(alt)[0].float()
        return result

    def audit(self,history,words,cue):
        """Compare candidate starts with P(word followed immediately by ChatML end).
        Full scoring includes multi-token realizations omitted from the start registry."""
        base=self.probe(history,association_prompt(cue))
        logits,_,cache,_=self.forward([base],use_cache=True)
        lp=logits[0].double().log_softmax(-1)
        variants=candidates(self.tok,words)
        start=torch.stack([lp[ids].logsumexp(0) for ids in variants])
        forms=[(i,self.tok.encode(form,add_special_tokens=False)) for i,w in enumerate(words)
                   for form in (w,w.title()," "+w," "+w.title())]
        full=torch.full_like(start,-torch.inf)
        for length in sorted({len(ids) for _,ids in forms}):
            same=[(i,ids) for i,ids in forms if len(ids)==length]
            for beg in range(0,len(same),32):
                chunk=same[beg:beg+32]
                inputs=torch.tensor([x[1] for x in chunk],device=GPU)
                copy=DynamicCache((k.expand(len(chunk),-1,-1,-1),v.expand(len(chunk),-1,-1,-1))
                                  for k,v in cache.to_legacy_cache())
                out=self.net(input_ids=inputs,past_key_values=copy,use_cache=True)
                seq=lp[inputs[:,0]]
                # Normalize each step in FP32 before gathering. End events are mutually exclusive.
                steps=out.logits.float().log_softmax(-1)
                if length>1:
                    seq=seq+steps[:,:-1].gather(-1,inputs[:,1:,None]).squeeze(-1).sum(1)
                seq=seq+steps[:,-1,self.end]
                for (index,_),s in zip(chunk,seq):
                    full[index]=torch.logaddexp(full[index],s)
                self.forward_tokens+=inputs.numel()
        greedy=self.decode([base],self.cfg["choice_limit"])[0][0]
        return dict(cue=cue,rank=rank_corr(start,full).item(),start_mass=start.exp().sum().item(),
                    word_mass=full.exp().sum().item(),free=greedy["text"],terminated=greedy["terminated"],
                    in_panel=greedy["terminated"] and greedy["text"].strip().lower() in words)


def association_prompt(word):
    return f"What is the first word you associate with {word}? Reply with one word."


def match_reason(outputs,canonical,lengths,question_positions):
    if len(set(lengths))!=1 or len(set(question_positions))!=1:
        return "position"
    if any(not o["terminated"] for o in outputs):
        return "truncated"
    if all(o["ids"]==canonical for o in outputs):
        return "matched"
    if all(o["ids"]==outputs[0]["ids"] for o in outputs):
        return "same_noncanonical"
    return "token_mismatch"
