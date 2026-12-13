import itertools
import json
import tempfile
from pathlib import Path

import torch
from .device import select
from .experiment import load_unit,save_unit
from .graphs import association,geometry,offdiag,theory
from .io import digest
from .model import Reader,match_reason
from .stimuli import BANK,panel,candidates,validate,score_choice


def check_model(size):
    reader=Reader(size)
    pairs=validate(reader.tok)
    primary=panel("primary")
    history=pairs[0]["versions"]["A1"]+[{"role":"user","content":"What is two plus three? Give only the digit."},
              {"role":"assistant","content":"5"}]
    prefix=reader.format(history)
    probe=reader.probe(history,"What word goes with bread?")
    other=reader.probe(history,"What word goes with night?")
    lp,h,_,_=reader.forward([probe],reader.layers)
    lp2,h2,_,_=reader.forward([probe],reader.layers)
    joint=reader.forward([probe,other])[0]
    rev=reader.forward([other,probe])[0].flip(0)
    _,_,cache,_=reader.forward([prefix],use_cache=True)
    tail=torch.tensor([probe[len(prefix):]],device="cuda:0")
    cached=reader.net(input_ids=tail,past_key_values=cache,use_cache=True,logits_to_keep=1).logits[:,-1].float()
    ids=torch.tensor([probe],device="cuda:0")
    explicit=reader.core(input_ids=ids,attention_mask=torch.ones_like(ids),position_ids=torch.arange(ids.shape[1],device=ids.device)[None,:],output_hidden_states=True,use_cache=False).hidden_states
    hook_error=max(float((h[k]-explicit[k][:,-1].float()).abs().max()) for k in reader.layers[:-1])
    final_error=float((reader.core.norm(h[28].bfloat16()).float()-explicit[-1][:,-1].float()).abs().max())
    suffix=[{"role":"user","content":"What is two plus three? Give only the digit."},{"role":"assistant","content":"5"}]
    histories=[x+suffix for x in (pairs[0]["versions"]["A1"],pairs[0]["versions"]["B1"])]
    reset=[reader.probe(x[-2:],"What is the next word?") for x in histories]
    assert reset[0]==reset[1]
    rr=reader.forward([reset[0]])[0]-reader.forward([reset[1]])[0]
    assert rr.abs().max()==0 and torch.equal(lp,lp2) and torch.equal(h[21],h2[21])
    assert hook_error==0 and final_error==0, (hook_error,final_error)
    chosen=[int(s.argmax(-1).item()) for s in (lp,joint[:1],rev[:1],cached)]
    full_order_equal=bool(torch.equal(joint,rev))
    assert full_order_equal
    native=[reader.probe(history,"The word under consideration is "+w,True) for w in primary]
    assert all(reader.tok.decode(s).endswith(" "+w) for s,w in zip(native,primary))
    for expected in ("same_noncanonical","truncated","token_mismatch","position"):
        x=[dict(ids=[12,13],terminated=True) for _ in range(4)]
        lengths=[7]*4
        if expected=="same_noncanonical": [o.update(ids=[12,14]) for o in x]
        if expected=="truncated": x[2]["terminated"]=False
        if expected=="token_mismatch": x[1]["ids"]=[13,12,13]
        if expected=="position": lengths[1]+=1
        assert match_reason(x,[12,13],lengths,[4]*4)==expected
    assert score_choice("Apple.","apple","pie")==1 and score_choice("apple or pie","apple","pie")==0
    try:
        select([["0","Quadro T2000","x","bus","4096","4000","x"]])
        raise AssertionError("Missing Ada accepted")
    except RuntimeError:
        pass
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"unit.pt"
        save_unit(path,{"v":torch.ones(1,device="cuda:0")},"abc")
        assert load_unit(path,"abc") is not None and load_unit(path,"def") is None
        with path.open("ab") as f: f.write(b"changed")
        assert load_unit(path,"abc") is None
    natural=reader.decode([reader.format(histories[0][:-1],True)],10)[0][0]
    return dict(size=size,checkpoint=reader.cfg["models"][size],template_digest=digest(reader.tok.chat_template),
                reset_max=float(rr.abs().max()),repeat_max=float((lp-lp2).abs().max()),
                singleton_batch_max=float((lp-joint[:1]).abs().max()),cache_full_max=float((lp-cached).abs().max()),
                batch_reorder_equal=full_order_equal,top_tokens=chosen,hook_max=hook_error,final_norm_max=final_error,
                natural_smoke=natural,candidate_forms={w:v for w,v in zip(primary,candidates(reader.tok,primary))},
                planned_pairs=len(pairs),policy="Independent full replay at fixed batch sizes. KV caching only within a generated response and full-word audit.")
