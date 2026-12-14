"""Coherent complete responses on independent probe tries, with disjoint residual prefix regions."""
from contextlib import nullcontext
import time
from transformers import AutoModelForCausalLM,AutoTokenizer,DynamicCache
from persona_associations.device import gpu_tree
from phase3.generation import Subject
from .common import *

class Reader(Subject):
    def __init__(self,name,precision):
        self.name=name;folder,revision=CFG["models"][name];path=ROOT/".local/models"/folder
        for f in [path/"config.json",path/"tokenizer.json",*path.glob("*.safetensors")]:
            assert (path/".cache/huggingface/download"/(f.name+".metadata")).read_text().splitlines()[0]==revision
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        if self.tok.pad_token_id is None:self.tok.pad_token=self.tok.eos_token
        self.dtype={"bf16":torch.bfloat16,"fp32":torch.float32}[precision]
        self.net=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=self.dtype,device_map={"":"cuda:0"},attn_implementation="sdpa").eval()
        self.core=self.net.model;n=self.net.config.num_hidden_layers
        self.layers=[max(1,n//4),n//2,3*n//4,n]
        self.end=self.tok.eos_token_id if name=="nemo" else self.tok.convert_tokens_to_ids("<|im_end|>" if name=="qwen" else "<|end|>")
        eos=self.net.generation_config.eos_token_id
        self.stops=set(eos if isinstance(eos,list) else [eos])|{self.end}
        self.cfg={"choice_limit":10};self.forward_tokens=0;self.generated_tokens=0
        self.tries={};self.layouts={};v=read(PRIOR/"vocabulary.json")
        self.surfaces={k:v["surfaces"].get(k,[]) for k in set(v["nested"]+CFG["extended"])}
        self.root_bins=torch.arange(self.net.config.vocab_size,device=GPU)%32
        gen=torch.Generator(device=GPU).manual_seed(seed("projection "+name))
        self.sketch=torch.randn(self.net.config.hidden_size,32,device=GPU,generator=gen,dtype=torch.float32)/self.net.config.hidden_size**.5
        gpu_tree([*self.net.parameters(),*self.net.buffers()])
        assert next(self.net.parameters()).dtype==self.dtype and not torch.backends.cuda.matmul.allow_tf32
    def native(self,w):
        return self.events(w)

    def layout(self,tails,menus):
        key=(tuple(map(tuple,tails)),tuple(map(tuple,menus)))
        if key in self.layouts:return self.layouts[key]
        ids=[];positions=[];edges=[];steps=[];word_ids=[];first=[];roots=[];variant_offset=0
        width=max(map(len,menus))
        for c,(tail,words) in enumerate(zip(tails,menus,strict=True)):
            assert len(tail)>0 and len(set(words))==len(words)
            begin=len(ids);ids.extend(tail);positions.extend(range(len(tail)))
            for k in range(len(tail)):edges.extend((k+begin,j+begin) for j in range(k+1))
            root=len(ids)-1;roots.append(root);nodes={():root};seen=set()
            for j,w in enumerate(words):
                for seq in self.native(w):
                    assert seq and seq not in seen and self.end not in seq
                    seen.add(seq);word_ids.append(c*width+j);first.append(seq[0])
                    for k,tok in enumerate((*seq,self.end)):
                        parent=seq[:k];steps.append((nodes[parent],tok,variant_offset))
                        child=seq[:k+1]
                        if k<len(seq) and child not in nodes:
                            n=len(ids);nodes[child]=n;ids.append(tok);positions.append(len(tail)+k)
                            edges.extend((n,t) for t in range(begin,root+1))
                            edges.extend((n,nodes[child[:z]]) for z in range(1,len(child)+1))
                    variant_offset+=1
        def ten(ls):return torch.tensor(ls,device=GPU,dtype=torch.long)
        mask=torch.zeros(len(ids),len(ids),device=GPU,dtype=torch.bool)
        if edges:
            u,v=zip(*edges);mask[ten(u),ten(v)]=True
        parents,toks,path=map(ten,zip(*steps))
        values=(ten(ids),ten(positions),mask,ten(roots),parents,toks,path,ten(word_ids),ten(first),width)
        # Keep fixed repeatedly used instruments. Very large discovery menus are single-use.
        if len(ids)<1500 and len(self.layouts)<128:self.layouts[key]=values
        return values

    def allowed_mask(self,visible):
        return torch.zeros_like(visible,dtype=self.dtype).masked_fill_(~visible,torch.finfo(self.dtype).min)[None,None]
    def prefix(self,ids,answer_pos,policy=None,patch=None):
        n=len(ids);tok=tensor([ids],torch.long);indices=tensor([[answer_pos]],torch.long)
        mask=None
        if policy and policy.get("suffix",False):
            visible=torch.ones(n,n,device=GPU,dtype=torch.bool).tril()
            visible[policy["start"]:,policy["keys"]]=False
            mask=self.allowed_mask(visible)
        with self.vectors(indices) as capt:
            with (patch if patch is not None else nullcontext()):
                ref=self.core(input_ids=tok,attention_mask=mask,use_cache=True)
        anc=torch.stack([capt[l][0,0]@self.sketch for l in self.layers])
        self.forward_tokens+=n
        return ref.past_key_values,anc
    def measure(self,history,complete,answer_pos,questions,menus,*,cached=True,group=2,policy=None,patch=None):
        rows=[self.prompt(history,q) for q in questions]
        assert all(r[:len(complete)]==complete and len(r)>len(complete) for r in rows)
        n=len(complete);cache,anchor=self.prefix(complete,answer_pos,policy,patch) if cached else (None,None)
        out=[];tailpart=[];state=[];min_raw=1
        for s in range(0,len(rows),group):
            tails=[r[n:] for r in rows[s:s+group]];words=menus[s:s+group]
            ids,pos,tree,roots,parents,toks,variant,owner,first,width=self.layout(tails,words)
            m=len(ids);left=torch.ones(m,n,dtype=torch.bool,device=GPU)
            if policy and policy.get("probe",False):left[:,policy["keys"]]=False
            visible=torch.cat((left,tree),1)
            if cached:
                # The underlying prefix tensors stay immutable; a branch receives a new cache object.
                branch=DynamicCache(cache.to_legacy_cache())
                kwargs=dict(input_ids=ids[None],past_key_values=branch,attention_mask=self.allowed_mask(visible),position_ids=(n+pos)[None],use_cache=True)
                indices=roots[None]
            else:
                whole=torch.zeros(n+m,n+m,dtype=torch.bool,device=GPU)
                whole[:n,:n]=torch.ones(n,n,dtype=torch.bool,device=GPU).tril()
                if policy and policy.get("suffix",False):whole[policy["start"]:n,policy["keys"]]=False
                whole[n:]=visible
                kwargs=dict(input_ids=torch.cat((tensor(complete,torch.long),ids))[None],attention_mask=self.allowed_mask(whole),position_ids=torch.cat((torch.arange(n,device=GPU),n+pos))[None],use_cache=False)
                indices=torch.cat((tensor([answer_pos],torch.long),n+roots))[None]
            with self.vectors(indices) as cap:
                h=self.core(**kwargs).last_hidden_state[0,-m:]
            self.forward_tokens+=m+(0 if cached else n)
            proj=torch.stack([cap[l][0]@self.sketch for l in self.layers])
            if not cached:anchor=proj[:,0];proj=proj[:,1:]
            state.append(proj)
            selected=torch.empty(len(parents),device=GPU,dtype=torch.double)
            buckets=torch.zeros(len(words),32,device=GPU,dtype=torch.double)
            for b in range(0,m,64):
                end=min(m,b+64);keep=(parents>=b)&(parents<end)
                law=self.net.lm_head(h[b:end]).double().log_softmax(-1)
                selected[keep]=law[parents[keep]-b,toks[keep]]
                hit=(roots>=b)&(roots<end)
                if hit.any():
                    all_first=law[roots[hit]-b].exp()
                    buckets[hit]=torch.zeros_like(buckets[hit]).scatter_add_(1,self.root_bins.expand(len(all_first),-1),all_first)
            chain=torch.zeros(len(owner),dtype=torch.double,device=GPU).scatter_add_(0,variant,selected).exp()
            p=torch.zeros(len(words)*width,device=GPU,dtype=torch.double).scatter_add_(0,owner,chain).reshape(len(words),width)
            named_buckets=torch.zeros(len(words)*32,device=GPU,dtype=torch.double).scatter_add_(0,(owner//width)*32+first%32,chain).reshape(-1,32)
            residual=buckets-named_buckets
            min_raw=min(min_raw,float(residual.min()))
            assert min_raw>=-2e-12 and float(p.sum(-1).max())<=1+2e-12
            assert float((p.sum(-1)+residual.sum(-1)-1).abs().max())<2e-12
            out.append(p);tailpart.append(residual)
        width=max(x.shape[1] for x in out)
        p=torch.cat([torch.nn.functional.pad(x,(0,width-x.shape[1])) for x in out])
        return dict(p=p,bins=torch.cat(tailpart),probe=torch.cat(state,1),answer=anchor,roundoff_min=min_raw)

    def natural(self,prompt,canon):
        generated,_,_=self.decode([prompt],max(7,len(canon)+3))
        result=generated[0]
        return dict(ids=result["ids"],text=result["text"],stopped=result["terminated"],expected=canon,exact=result["terminated"] and result["ids"]==canon)
