"""Test behavioral explanations of frozen modes and directly compare learned graph supports."""
from .cohort import *
from .modes import angular
from .controls import descriptors,off
from .stats import centered_contributions
from .predictors import models
from phase8.coupling import covars,corr,remove_stratum,scale_from,moments,edges
from phase4.design import original

def behavior(m,phase):
    ref=load_arrays(OUT/"modes"/(m+".npz"));sem=load_arrays(OUT/"semantic.npz")
    names=read(OUT/"semantic.json")["ids"]
    def features(n):
        fs,p=full(m,n);z=contrast(p).flatten(2);h=covars(p,fs)
        # Obtain exact native token counts and placement by wording, in addition to the full-law metrics.
        split=torch.stack([p[:,2*w:2*w+2][:,:,ix][:,:,:,ix] for w,ix in enumerate(partitions()[0])],1)
        v,mentioned=descriptors(fs,split,m);i={f:j for j,f in enumerate(names[str(n)])}
        rs=sem["related_"+str(n)][[i[f["id"]] for f in fs],:64]
        pc=ref["repro"][:8].reshape(8,64,64);node=(pc.abs().sum(2)+pc.abs().sum(1))/2
        density=unit(node)@unit(rs).T
        source=h[:,:,:6]
        extra=torch.cat([source,v[:,:,-6:],h[:,:,8:10],density.T[:,None].expand(-1,2,-1)],-1)
        y=(z-ref["mean"])@ref["repro"][:8].T
        return fs,extra,y,z,p
    tr,ht,yt,zt,_=features(6);fs,h,y,z,p=features(phase)
    a=ht.flatten(0,1);center=a.mean(0);scale=a.std(0).clamp_min(1e-8);a=(a-center)/scale
    b=yt.flatten(0,1);mu=b.mean(0);s=torch.linalg.solve(a.T@a+.15*len(a)*eye(a.shape[1]),a.T@(b-mu))
    held=((h-center)/scale)@s+mu
    corrrows=[]
    labels=["coverage","coarse_entropy","self_mass","maximum","concentration","largest_complement",
        "native_tokens","opening_topic_tokens","words","unique_words","probe_words","characters","lexical_overlap","vocabulary_size"]+["semantic_exposure_"+str(i+1) for i in range(8)]
    hcenter=remove_stratum(h,strata(fs,phase));ycenter=remove_stratum(y,strata(fs,phase))
    for k in range(8):
        vals=y[:,:,k].flatten();yp=held[:,:,k].flatten();co=[]
        for j,label in enumerate(labels):
            co.append(dict(variable=label,r=float(corr(h[:,:,j].flatten(),vals)),within_group_r=float(corr(hcenter[:,:,j].flatten(),ycenter[:,:,k].flatten())),standardized_development_slope=float(s[j,k])))
        corrrows.append(dict(mode=k+1,features=co,held_model_r=float(corr(yp,vals)),held_R2=float(1-((yp-vals)**2).sum()/(vals-mu[k]).square().sum().clamp_min(1e-30))))
    # Independent loading patterns with separately described positive and negative lobes.
    old=ref["repro"][:8].reshape(8,64,64);neutral=refs(m)["a"][:64,:64]
    lobes=[]
    for k,a in enumerate(old):
        for sign in (1,-1):
            w=(sign*a).clamp_min(0).square();w=w/w.sum().clamp_min(1e-50)
            lobes.append(dict(mode=k+1,sign=sign,cue_effective=float(1/w.sum(1).square().sum()),destination_effective=float(1/w.sum(0).square().sum()),
               neutral_weighted_mass=float((w*neutral).sum()),self_energy=float(w.diagonal().sum()),semantic_similarity=float((w*sem["word_cosine"][:64,:64]).sum()),
               target_frequency=float(w.sum(0)@sem["logfreq"][:64]),target_concreteness=float(w.sum(0)@sem["concrete"][:64]),
               top_cues=[WORDS[i] for i in w.sum(1).topk(4).indices.tolist()],top_destinations=[WORDS[i] for i in w.sum(0).topk(4).indices.tolist()]))
    pooled=zt.flatten(0,1);mu=pooled.mean(0);u=ref["uncentered"]
    broad={str(k):dict(uncentered_energy=float((pooled@u[:k].T).square().sum()/pooled.square().sum()),
        mean_direction_energy=float((mu@u[:k].T).square().sum()/mu.square().sum())) for k in (1,4,8)}
    nodes=load_arrays(V8/"coupling"/(m+".npz"))["nodes"];i,j,dis=edges(nodes,None);i,j=i[dis],j[dis]
    def link_parts(data,k):
        target=data[:,:,nodes];scale=scale_from(target)
        raw=moments(target/scale)[0][i,j]
        remainder=(data-(data@u[:k].T)@u[:k])[:,:,nodes]
        resid=moments(remainder/scale)[0][i,j]
        return raw,raw-resid,resid
    for k in (1,4,8):
        a,a1,a2=link_parts(zt,k);b,b1,b2=link_parts(z,k)
        def center(v):return v-v.mean()
        scale=center(a).norm()*center(b).norm();terms=[float((center(left)@center(right))/scale) for left,right in ((a1,b1),(a1,b2),(a2,b1),(a2,b2))]
        assert abs(sum(terms)-float(corr(a,b)))<1e-9
        amplitude=remove_stratum(z@u[:k].T,strata(fs,phase))
        broad[str(k)].update(profile_r=float(corr(a,b)),fixed_scale_residual_r=float(corr(a2,b2)),
            additive_profile_terms=terms,axis_rewrite_r=[float(corr(v[:,0],v[:,1])) for v in amplitude.unbind(2)],
            primary_axis_overlap=float((u[0]@ref["repro"][0]).square()))
    return dict(families=len(fs),descriptors=labels,fits=corrrows,lobes=lobes,uncentered_geometry=broad)

def support(m,phase):
    fs,z,ok=cohort(m,phase);B=uniform_blocks(fs,ok,phase);x,y=pairs(z);p=pack(m);g=pick(p,"graph")
    # Same frozen measurement coordinates at both checkpoints. Independent changes to support and scale.
    other=next(k for k in MODELS if k!=m);p2=pack(other);h=pick(p2,"graph")
    one=set(p["s"][g["i"]].tolist());two=set(p2["s"][h["i"]].tolist())
    tgt=set(p["t"][g["j"]].tolist());tgt2=set(p2["t"][h["j"]].tolist())
    yp=graph_predict(x,g,len(p["t"]));original=score_blocks(yp,y,B);data={}
    for name,prediction in (("original",yp),("cross_checkpoint",graph_predict(x,h,len(p["t"]))),
                     ("source_below_scale_floor",graph_predict(x,{**g,"sx":g["sx"].clamp_min(g["sx"].quantile(.25))},len(p["t"])))):
        M=score_blocks(prediction,y,B);a,b,d=advantages(orient(M));data[name]=dict(correct=ci(a,160),incorrect=ci(b,161),delta=ci(d,162),continuous=ci(advantages(M)[2],163))
    nr=[]
    from phase8.operators import random_routes
    for j in range(24):
        alt=graph_predict(x,g,len(p["t"]),random_routes(g,j));zz=score_blocks(alt,y,B);nr.append(torch.stack([advantages(zz)[2],advantages(orient(zz))[2]]))
    null=torch.stack(nr)
    fixed=advantages(orient(original))[2]
    return dict(source_overlap=len(one&two)/len(one|two),target_overlap=len(tgt&tgt2)/len(tgt|tgt2),source_cells=len(one),target_cells=len(tgt),
        sensitivity=data,rewired_substitution_distribution=null.mean(2).quantile(tensor([.025,.5,.975]),dim=0).tolist(),
        observed_minus_rewired_order=ci(fixed-null[:,1].mean(0),165),observed_minus_rewired_cosine=ci(advantages(original)[2]-null[:,0].mean(0),166))

def checkpoint_crossing(phase):
    from itertools import permutations,product
    data={}
    for m in MODELS:
        fs,z,ok=cohort(m,phase);x,y=pairs(z);data[m]=(fs,ok,x,y,pack(m))
    assert [f["id"] for f in data["qwen"][0]]==[f["id"] for f in data["phi"][0]]
    B=uniform_blocks(data["qwen"][0],data["qwen"][1]&data["phi"][1],phase)
    cells={};rows=[]
    for src,op,dst in product(("qwen","phi"),repeat=3):
        book=data[op][4];yp=graph_predict(data[src][2],pick(book,"graph"),len(book["t"]))
        mat=score_blocks(yp,data[dst][3],B)
        o=advantages(orient(mat));c=advantages(mat)
        cells[src,op,dst]=(o[2],c[2])
        rows.append(dict(source=src,operator=op,target=dst,order=ci(o[2],1081),cosine=ci(c[2],1082),
            order_correct=ci(o[0],1083),order_wrong=ci(o[1],1084)))
    labels=("source_measurement","sparse_operator","target_measurement")
    parts={}
    for metric,k in (("order",0),("cosine",1)):
        total=cells["phi","phi","phi"][k]-cells["qwen","qwen","qwen"][k]
        contrib=total.new_zeros(3,len(B))
        for perm in permutations(range(3)):
            selected=["qwen"]*3
            for bit in perm:
                before=cells[tuple(selected)][k];selected[bit]="phi"
                contrib[bit]+=(cells[tuple(selected)][k]-before)/6
        error=float((contrib.sum(0)-total).abs().max());assert error<2e-12
        parts[metric]=dict(total=ci(total,1085),components={tag:ci(v,1086) for tag,v in zip(labels,contrib)},max_identity_error=error)
    return dict(quartets=len(B),cells=rows,attribution=parts,
        interpretation="The eight measured combinations are descriptive interventions on the observer tuple. The contributions average each factor's increment over all six paths from all-Qwen to all-Phi. The crossed tuples do not isolate model architecture.")

def pool_ci():
    d=read(OUT/"design.json");by={v["id"]:v for v in read(DATA/"matched.json")};result={}
    for m in MODELS:
        scores=load_arrays(OUT/"scores"/f"9_{m}.npz");idx=scores["blocks"][:,0].tolist();p=tensor([by[d["assigned"][i]]["pool"] for i in idx],torch.long)
        vals=scores["sparse_order_delta"];g,pinv=p.unique(return_inverse=True);M=torch.nn.functional.one_hot(pinv,len(g)).double()
        sum_=M.T@vals;n=M.sum(0);draw=torch.randint(len(g),(8192,len(g)),device=GPU,generator=rng(2003))
        boot=sum_[draw].sum(1)/n[draw].sum(1);b=boot.quantile(tensor([.025,.975])).tolist()
        result[m]=dict(pools=len(g),quartets=len(p),mean=float(vals.mean()),lo=b[0],hi=b[1])
    return result

def run(args,device):
    phase=int(args[0]);out={m:dict(behavior=behavior(m,phase),support=support(m,phase)) for m in MODELS}
    put(OUT/f"interpretation_{phase}.json",dict(device=device,models=out,checkpoint_factorial=checkpoint_crossing(phase),pool_cluster_sensitivity=pool_ci() if phase==9 else None))