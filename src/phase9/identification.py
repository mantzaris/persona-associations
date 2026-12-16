"""Frozen matching rules with and without the signs of the observed orders."""
from .cohort import *
from .stats import retrieval,permutations
from .predictors import models,lowrank
from .controls import off

def groups(fs,ok,phase,k):
    # Assign candidates using metadata before applying exact-answer eligibility.
    codes={}
    for i,f in enumerate(fs):
        key=(f["pool"] if k>=8 else f["block"]) if phase==9 else (f["block"] if phase==8 else f["index"]%16)
        codes.setdefault(key,[]).append(i)
    if phase==9:
        base=list(codes.values())
        if k==16:
            blocks=base.copy();base=[]
            def cost(a,b):
                f,h=fs[a[0]],fs[b[0]]
                return (sum(f[u]!=h[u] for u in ("anchor","bookend","source","suffix")),sum(s!=t for s,t in zip(f["domains"],h["domains"])),b[0])
            while len(blocks)>1:
                left=blocks.pop(0);right=min(blocks,key=lambda b:cost(left,b));blocks.remove(right);base.append(left+right)
    else:
        base=list(codes.values())
        if phase==8 and k>4:
            wide={}
            for q in base:
                f=fs[q[0]];key=tuple(f.get(n) for n in ("source","anchor","bookend","suffix"))
                wide.setdefault(key,[]).extend(q)
            base=list(wide.values())
    raw=[v[i:i+k] for v in base for i in range(0,len(v)-k+1,k)]
    out=[v for v in raw if bool(ok[v].all())]
    return tensor(out,torch.long) if out else None

def parent_quartets(fs,B,phase):
    if phase>=8:
        return tensor([fs[j]["block"] for j in B[:,0].tolist()],torch.long)
    counts={};keys=[]
    for f in fs:
        schedule=f["index"]%16
        count=counts.get(schedule,0)
        keys.append((schedule,count//4));counts[schedule]=count+1
    lookup={key:j for j,key in enumerate(dict.fromkeys(keys))}
    return tensor([lookup[keys[j]] for j in B[:,0].tolist()],torch.long)

def measures(p,y,B,b):
    a=p[B];t=y[B];signed=unit(a)@unit(t).transpose(-1,-2)
    ans={"signed_cosine":signed,"absolute_cosine":signed.abs()}
    def dist(x,y):return -torch.cdist(x,y)
    ans["euclidean_signed"]=dist(a,t);ans["euclidean_hidden"]=torch.maximum(dist(a,t),dist(a,-t))
    sd=b["target_sd"];w=(sd.square()+.25*sd.square().mean()).rsqrt()
    ans["covariance_distance"]=torch.maximum(dist(a*w,t*w),dist(a*w,-t*w))
    v=b["modes"][:8];ans["reproducible_mode"]=(unit(a@v.T)@unit(t@v.T).transpose(1,2)).abs()
    return ans

def anonymous(m,fs,z):
    _,tr,ok=old_data(m,6);tr=tr[ok].clamp_min(0).sqrt();mask=~eye(32).bool()
    a=tr[:,0,0][:,mask];y=tr[:,1].mean(1)[:,mask];u=a.mean(0);v=y.mean(0)
    l,r=lowrank(a-u,y-v,.30,8)
    source=z[:,0,0].sqrt()[:,mask]-u
    # Target order hidden from the observer, deterministically balanced across IDs.
    order=tensor([f["index"]%2 for f in fs],torch.long)
    target=z[arange(len(fs)),1,order].sqrt()[:,mask]-v
    return source@l@r,target

def joint(mat):
    k=mat.shape[-1];perms=permutations(k)
    total=mat[:,arange(k),perms].sum(-1)
    winners=(total>=total.max(1,keepdim=True).values-1e-9).double()
    hits=(perms==arange(k)).double().mean(1)
    return ci((winners@hits)/winners.sum(1),908)

def evaluate(m,phase):
    fs,z,ok=cohort(m,phase);x,y=pairs(z);p,b=models(m,x,False);book=pack(m);g=pick(book,"graph")
    src=unit(g["mean_x"].reshape(1,-1));dst=unit(g["mean_y"].reshape(1,-1))
    gp=graph_predict(off(x,src),g,len(book["t"]));raw=p["sparse"]
    ap,ay=anonymous(m,fs,z);results=[];assign={}
    for k in (2,4,8,16):
        B=groups(fs,ok,phase,k)
        if B is None:continue
        mats=measures(raw,y,B,b)
        def geo(a,h):return unit(a[B])@unit(h[B]).transpose(1,2)
        mats.update(generic_removed=geo(off(gp,dst),off(y,dst)).abs(),residual=geo(p["residual_only"],y-p["global_low"]).abs(),
            learned_ridge=geo(p["ridge"],y).abs(),learned_signed_ridge=geo(p["ridge"],y),anonymous_one_history=geo(ap,ay))
        clusters=parent_quartets(fs,B,phase) if k==2 else None
        for name,mat in mats.items():
            value=retrieval(mat,clusters=clusters)
            if name=="residual":
                # For an incorrect candidate, subtract its own source-based broad prediction.
                # This is a candidate-library residual matching task, separate from source-only prediction.
                value["library_requires_candidate_source"]=True
            value.update(model=m,method=name,k=k,groups=len(B),chance=1/k)
            results.append(value)
            if k==4:assign[name]=joint(mat)
    return results,assign

def run(args,device):
    phase=int(args[0]);out={};rows=[]
    for m in MODELS:
        vals,assign=evaluate(m,phase);out[m]=dict(tasks=vals,joint_quartet=assign)
        for r in vals:rows.append(dict(model=m,method=r["method"],k=r["k"],groups=r["groups"],chance=r["chance"],top1=r["top1"]["mean"],
             lo=r["top1"]["lo"],hi=r["top1"]["hi"],mrr=r["mrr"]["mean"],top2=r["top2"]["mean"],excess=r["matched_advantage"]["mean"],fano_bits=r["fano_bits"]))
    table("identification_"+str(phase),rows)
    put(OUT/f"identification_{phase}.json",dict(device=device,models=out,
        bounds="Plug-in Fano lower bound in bits for a uniform index, clipped to zero for chance or worse. Two-way intervals resample the enclosing matched quartet and retain the original pair weighting. Larger sets resample whole candidate groups. Quartets use all 24 simultaneous assignments; ties receive fractional credit.",
        tasks="Cosines with a sign reveal order. Absolute cosines and sign-invariant distances hide it. Disjoint source and target word panels are used throughout. The anonymous task uses only one history on each side and historical centering. Size 16 joins the closest available eight-family pools by registered categorical priority."))