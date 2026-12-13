"""Packed, causally isolated teacher-forced branches with full-vocabulary normalization."""
import contextlib
import hashlib
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from persona_associations.device import gpu_tree
from persona_associations.model import Reader as Decoder, association_prompt
from .common import *
from .materials import format_prompt,BEHAVIOR

MODELS={"qwen":("7B","a09a35458c702b33eeacc393d103063234e8bc28","<|im_end|>"),"phi":("phi-review","cfbefacb99257ffa30c83adab238a50856ac3083","<|end|>")}
def forms(w):
    return tuple(dict.fromkeys((w,w.title()," "+w," "+w.title())))
class Model(Decoder):
    def __init__(self,name):
        folder,rev,term=MODELS[name];p=ROOT/".local/models"/folder
        for f in [p/"config.json",*p.glob("*.safetensors"),p/"tokenizer.json"]:
            assert (p/".cache/huggingface/download"/(f.name+".metadata")).read_text().splitlines()[0]==rev
        self.tok=AutoTokenizer.from_pretrained(p,local_files_only=True)
        self.net=AutoModelForCausalLM.from_pretrained(p,local_files_only=True,dtype=torch.bfloat16,device_map={"":"cuda:0"},attn_implementation="sdpa").eval()
        self.name=name;self.core=self.net.model
        self.layers=[7,14,21,28] if name=="qwen" else [8,16,24,32]
        self.end=self.tok.convert_tokens_to_ids(term)
        self.stops=set(self.net.generation_config.eos_token_id)
        self.cfg={"choice_limit":8};self.forward_tokens=0;self.generated_tokens=0;self.tries={}
        gpu_tree([*self.net.parameters(),*self.net.buffers()])
    def format(self,messages,gen=True):
        return format_prompt(self.tok,messages) if gen else self.tok.apply_chat_template([dict(role="system",content="You are a helpful assistant."),*messages],tokenize=True,add_generation_prompt=False)
    def prompt(self,h,text):
        return self.format(h+[dict(role="user",content=text)])
    def enc(self,s):
        return self.tok.encode(s,add_special_tokens=False)
    def anchors(self,histories,q,answer):
        prompts=[self.prompt(h,q) for h in histories]
        outs,lps,_=self.decode(prompts,7,track_dist=True)
        canonical=self.enc(answer)+[self.end]
        records=[]
        for k,(row,o) in enumerate(zip(prompts,outs)):
            p=lps[0][k].exp()
            caps=self.format(histories[k]+[dict(role="user",content=q),dict(role="assistant",content=answer)],False)
            assert caps[:len(row+canonical)]==row+canonical
            records.append(dict(generated=o["text"],ids=o["ids"],canonical=canonical,terminated=o["terminated"],
                matched=o["ids"]==canonical,question_offset=len(self.format(histories[k],False)),answer_offset=len(row),
                p_first=float(p[canonical[0]]),first_margin=float(p.topk(2).values.diff().neg()[0]),
                generated_step_p=[float(lps[s][k,t].exp()) for s,t in enumerate(o["ids"])],
                prompt_hash=hashlib.sha256(str(row).encode()).hexdigest()))
        return records
    @contextlib.contextmanager
    def vectors(self,indices):
        data={};handles=[]
        def hook(l):
            def take(_,inputs,output):
                x=output[0] if isinstance(output,tuple) else output
                data[l]=x[torch.arange(x.shape[0],device=GPU)[:,None],indices].float().clone()
            return take
        for l in self.layers: handles.append(self.core.layers[l-1].register_forward_hook(hook(l)))
        try: yield data
        finally:
            for h in handles:h.remove()
    def anchor_vectors(self,h,q,answer):
        prefix=self.prompt(h,q);ids=prefix+self.enc(answer)+[self.end]
        # End of the preceding assistant turn, final visible answer token, generated terminator.
        prior=self.format(h,False)
        ctx=max(i for i,t in enumerate(prior) if t==self.end) if h else 0
        indices=torch.tensor([[ctx,len(ids)-2,len(ids)-1]],device=GPU)
        with self.vectors(indices) as data:
            self.core(input_ids=torch.tensor([ids],device=GPU),use_cache=False)
        return torch.stack([data[l][0] for l in self.layers])
    def trie(self,words):
        key=tuple(words)
        if key in self.tries:return self.tries[key]
        paths=[()];idx={():0};variants=[];owners=[]
        for j,w in enumerate(words):
            for form in forms(w):
                ids=self.enc(form)
                for length in range(1,len(ids)+1):
                    prefix=tuple(ids[:length])
                    if prefix not in idx:idx[prefix]=len(paths);paths.append(prefix)
                variants.append(tuple(ids));owners.append(j)
        assert len(set(variants))==len(variants)
        steps=[(idx[seq[:k]],t,n) for n,seq in enumerate(variants) for k,t in enumerate((*seq,self.end))]
        branch=torch.zeros(len(paths)-1,len(paths)-1,dtype=torch.bool,device=GPU)
        for i,seq in enumerate(paths[1:]):
            for k in range(1,len(seq)+1): branch[i,idx[seq[:k]]-1]=True
        ten=lambda a:torch.tensor(a,dtype=torch.long,device=GPU)
        obj=(ten([p[-1] for p in paths[1:]]),ten([len(p) for p in paths[1:]]),branch,
            *(ten(v) for v in zip(*steps)),ten(owners),len(words))
        self.tries[key]=obj
        return obj
    def score(self,rows,words,cue_positions=None,batch_size=8):
        tokens,depth,branch,parents,targets,variant,owner,n=self.trie(words)
        scores=[];vectors=[]
        for begin in range(0,len(rows),batch_size):
            sub=rows[begin:begin+batch_size];ids,prefix=self._batch(sub);b,s=ids.shape;t=len(tokens)
            inputs=torch.cat([ids,tokens.expand(b,-1)],1)
            positions=torch.cat([(prefix.cumsum(1)-1).clamp_min(0),prefix.sum(1,keepdim=True)-1+depth],1)
            # Real prefix tokens never see descendants; word paths see only their own ancestors.
            visible=torch.zeros(b,s+t,s+t,device=GPU,dtype=torch.bool)
            visible[:,:,:s]=prefix[:,None].bool()
            visible[:,:s,:s]&=torch.ones(s,s,dtype=torch.bool,device=GPU).tril()
            visible[:,s:,s:]=branch
            mask=torch.zeros(b,1,s+t,s+t,dtype=torch.bfloat16,device=GPU).masked_fill_(~visible[:,None],torch.finfo(torch.bfloat16).min)
            ix=torch.tensor([[s-len(row)+p] for row,p in zip(sub,(cue_positions or [0]*len(rows))[begin:begin+b])],device=GPU)
            hooks=self.vectors(ix) if cue_positions is not None else contextlib.nullcontext({})
            with hooks as caps:
                hidden=self.core(input_ids=inputs,attention_mask=mask,position_ids=positions,use_cache=False).last_hidden_state[:,s-1:]
            gpu_tree([hidden])
            if caps:vectors.append(torch.stack([caps[l][:,0] for l in self.layers]))
            # One denominator per trie node. Chunk vocabulary projection to bound device memory.
            flat=hidden.reshape(-1,hidden.shape[-1]);z=[]
            for chunk in flat.split(128):
                z.append(self.net.lm_head(chunk).float().logsumexp(-1))
            z=torch.cat(z).reshape(b,-1)
            # Gather exact BF16 vocabulary logits with the same GEMM kernel family as the full head.
            selected=torch.empty(b,len(parents),device=GPU)
            for start in range(0,hidden.shape[1],64):
                finish=min(hidden.shape[1],start+64)
                use=(parents>=start)&(parents<finish)
                logits=self.net.lm_head(hidden[:,start:finish]).float()
                selected[:,use]=logits[:,parents[use]-start,targets[use]]
            lps=selected-z[:,parents]
            sums=torch.zeros(b,len(owner),device=GPU,dtype=torch.double)
            sums.scatter_add_(1,variant.expand(b,-1),lps.double())
            scores.append(torch.stack([sums[:,owner==j].logsumexp(-1) for j in range(n)],1))
            self.forward_tokens+=sum(map(len,sub))+b*t
        matrix=torch.cat(scores)
        assert matrix.isfinite().all() and (matrix.exp().sum(1)<=1.00001).all()
        return matrix, torch.cat(vectors,1) if vectors else None
    def network(self,h,words):
        rows=[self.prompt(h,association_prompt(w)) for w in words]
        # Find last cue subtoken using the common prefix shared with the truncated user turn.
        positions=[]
        for w,row in zip(words,rows):
            short=self.prompt(h,"What is the first word you associate with "+w)
            end=next(i for i,(a,b) in enumerate(zip(row,short)) if a!=b)
            positions.append(end-1)
        logs,vec=self.score(rows,words,positions,batch_size=8 if len(words)<=64 else 4)
        first=vec[:,:32]
        center=first.mean(1);x=first-center[:,None]
        gram=x@x.transpose(-1,-2)
        sq=(gram.diagonal(dim1=-2,dim2=-1)[:,:,None]+gram.diagonal(dim1=-2,dim2=-1)[:,None,:]-2*gram).clamp_min(0)
        off=~torch.eye(len(first[0]),device=GPU,dtype=torch.bool)
        geom=-sq/sq[:,off].mean(-1)[:,None,None]
        return logs.float(),geom,center
    def behavioral(self,h,items=BEHAVIOR):
        data=[]
        for k,(cue,left,right) in enumerate(items):
            prompts=[f"Give the first word that comes to mind for {cue}. Reply with a single word.",
                f"Think of {cue}. Respond with one associated word."]
            if k%3==0: stem=f"Which word belongs in a group with {cue}?"
            elif k%3==1: stem=f"Complete the analogy: a related pair is to a connection as {cue} is to which word?"
            else: stem=f"Which word would you rank closer to {cue} in meaning?"
            prompts.extend([f"{stem} Choose {a} or {b}. Reply with the word alone." for a,b in ((left,right),(right,left))])
            rows=[self.prompt(h,q) for q in prompts]
            logs,_=self.score(rows,[left,right],batch_size=4)
            out,_,_=self.decode(rows,6)
            data.append(dict(cue=cue,left=left,right=right,logp=logs.tolist(),generated=[o["text"] for o in out],
                             terminated=[o["terminated"] for o in out]))
        return data
    def replay(self,h,words):
        rows=[self.prompt(h,association_prompt(w)) for w in words[:2]]
        scores,_=self.score(rows,words)
        errors=[]
        for i,row in enumerate(rows):
            for j,word in enumerate(words[:2]):
                paths=[]
                for form in forms(word):
                    ids=self.enc(form)
                    seq=ids+[self.end]
                    logits=self.net(input_ids=torch.tensor([row+ids],device=GPU),use_cache=False,logits_to_keep=len(seq)).logits[0].float()
                    paths.append(logits.log_softmax(-1).gather(1,torch.tensor(seq,device=GPU)[:,None]).sum())
                direct=torch.stack(paths).logsumexp(0)
                errors.append(dict(cue=words[i],response=word,direct=float(direct),packed=float(scores[i,j]),error=float((direct-scores[i,j]).abs())))
        assert max(e["error"] for e in errors)<.55,errors
        return errors
