"""Independent scorer for the primary contrast and the three secondary decisions."""
from .cohort import *
from .templates import DRAWS,material

def read_xy(m,phase):
    # Do not use the shared sqrt contrast, matrix scoring routine, or multiplications from the predictor.
    fs,raw,ok=cohort(m,phase)
    z=raw.sqrt();mask=~torch.eye(32,device=GPU,dtype=torch.bool)
    src=(z[:,0,0]-z[:,0,1])[:,mask];dst=(z[:,1,0]-z[:,1,1])[:,mask]
    return fs,ok,src,dst

def coefficient(p):
    graph=pick(p,"graph")
    mat=torch.zeros(len(p["s"]),len(p["t"]),device=GPU,dtype=torch.double)
    for v,route in zip(graph["weights"],graph["indices"]):
        i=graph["i"][route];j=graph["j"]
        mat[i,j]+=v*graph["sy"]/graph["sx"][route]
    return mat

def paired_scores(x,y,ids):
    pairs=[]
    for row in range(4):
        a=x[ids[:,row]];b=y[ids]
        numerator=(a[:,None]*b).sum(2)
        denominator=(a.square().sum(1).sqrt()[:,None]*b.square().sum(2).sqrt()).clamp_min(1e-80)
        pairs.append(numerator/denominator)
    return torch.stack(pairs,1)

def group_ids(fs,ok,phase):
    by={}
    for i in range(len(fs)):
        if bool(ok[i]):
            key=fs[i]["block"] if phase>=8 else fs[i]["index"]%16
            by.setdefault(key,[]).append(i)
    ids=[v[k:k+4] for v in by.values() for k in range(0,len(v)-3,4)]
    return tensor(ids,torch.long)

def direct_delta(mat):
    match=torch.where(mat>1e-9,1.,torch.where(mat< -1e-9,0.,.5)).double()
    pair=match.diagonal(dim1=1,dim2=2).sum(1)
    return pair/4-(match.sum((1,2))-pair)/12,match

def tail(score):
    import itertools
    perms=list(itertools.permutations(range(4)));counts=[]
    for pp in perms:counts.append(sum(score[:,i,j] for i,j in enumerate(pp))*2)
    count=torch.stack(counts,1).long()
    # Polynomial coefficient recursion by shifts, independent of convolution.
    dist=tensor([1.]);hit=int(2*score.diagonal(dim1=1,dim2=2).sum())
    for block in count:
        after=dist.new_zeros(len(dist)+8)
        for k in range(9):after[k:k+len(dist)]+=dist*(block==k).double().mean()
        dist=after
    return float(dist[hit:].sum())

def rademacher(v,seed,bilateral):
    z=v-v.mean();obs=v.mean()/v.std().clamp_min(1e-30);gen=rng(seed);n=0
    for j in range(0,32767,512):
        s=torch.randint(2,(min(512,32767-j),len(z)),generator=gen,device=GPU)*2-1
        b=s*z;mean=b.sum(1)/len(v)
        sd=((b-mean[:,None]).square().sum(1)/(len(v)-1)).sqrt().clamp_min(1e-30)
        value=mean/sd
        n+=int(((value.abs()>=obs.abs()-1e-12/len(v)**.5) if bilateral else (value>=obs-1e-12/len(v)**.5)).sum())
    return (1+n)/32768

def network(m,phase):
    fs,g,y,wt,*_=material(m,phase,"joint");n=len(g)
    ref=load_arrays(OUT/"template_scores"/f"{phase}_{m}_joint.npz")
    # Reconstruct each matched block entry as a sum over its strictly disjoint dyads.
    a,b=torch.triu(wt,diagonal=1).nonzero(as_tuple=True);weights=wt[a,b]
    mat=y.new_zeros(n,n);groups=[arange(n)[g==i] for i in g.unique()]
    for group in groups:
        q=y[group];ss=((q[:,0,a]*weights)@q[:,1,b].T+(q[:,0,b]*weights)@q[:,1,a].T)
        mat[group[:,None],group[None]]=ss
    err=max(float((mat[k][:,k]-ref["mat"][k][:,k]).abs().max()) for k in groups)
    assert err<2e-10
    obs=torch.stack([mat[k,k].mean() for k in groups]).mean();gen=rng(2130+MODELS.index(m));hits=0
    for j in range(0,DRAWS,96):
        batch=min(96,DRAWS-j);stat=mat.new_zeros(batch)
        for k in groups:
            ix=torch.rand(batch,len(k),device=GPU,generator=gen).argsort(1)
            stat+=mat[k,k[ix]].mean(-1)/len(groups)
        hits+=int((stat>=obs-1e-13).sum())
    return float(obs),(hits+1)/(DRAWS+1),err

def run(args,device):
    phase=int(args[0]);orig=read(OUT/f"predictions_{phase}.json");records={};preds={};eligible={}
    for m in MODELS:
        fs,ok,x,y=read_xy(m,phase);eligible[m]=ok;p=pack(m);a=x@coefficient(p);idx=group_ids(fs,ok,phase)
        scores=paired_scores(a,y,idx);delta,target=direct_delta(scores)
        saved=load_arrays(OUT/"scores"/f"{phase}_{m}.npz");error=float((scores-saved["sparse_matrix"]).abs().max())
        ep=tail(target);old=orig["models"][m]["observers"]["sparse"]
        assert error<5e-12 and abs(ep-old["exact"]["p"])<1e-12 and abs(float(delta.mean())-old["order_delta"]["mean"])<1e-12
        preds[m]=(a,y);records[m]=dict(family_count=len(fs),quartets=len(idx),delta=float(delta.mean()),exact_p=ep,max_cosine_error=error)
    common=group_ids(fs,eligible["qwen"]&eligible["phi"],phase)
    v=[direct_delta(paired_scores(*preds[m],common))[0] for m in ("phi","qwen")]
    ip=rademacher(v[0]-v[1],2201,True);assert ip==orig["interaction"]["two_sided_p"]
    # Explicitly assemble M6 and matched-null linear maps and compare with archived scores.
    m="phi";_,ok,x,y=read_xy(m,phase);idx=group_ids(fs,ok,phase);b=load_arrays(OUT/"observers/phi.npz")
    c=pick(b,"base");u=x-c["mu"];a=u@c["basis"].T
    broad=c["nu"]+a@c["coef"]+((u-a@c["basis"])@c["left"])@c["right"]
    g=pick(b,"res")
    def residual(routes,coeff):
        mm=x.new_zeros(x.shape[1],y.shape[1])
        for route,w in zip(routes,coeff):
            i=g["i"][route];j=g["j"];mm[i,j]+=w*g["sy"]/g["sx"][route]
        return x@mm
    def measure(h):
        v=(h*y).sum(1)/(h.norm(dim=1)*y.norm(dim=1)).clamp_min(1e-80);return v[idx].mean(1)
    improved=measure(broad+residual(g["indices"],g["weights"]))
    baseline=[measure(broad),measure(x@pack(m)["ridge_l"]@pack(m)["ridge_r"]),
              torch.stack([measure(broad+residual(i,j)) for i,j in zip(b["null_routes"],b["null_weights"])]).mean(0)]
    rp=max(rademacher(improved-q,2021,False) for q in baseline)
    assert rp==orig["models"][m]["residual_IUT"]
    ns,np,ne=network(m,phase);test=read(OUT/f"templates_{phase}.json")["models"][m]["joint"]
    assert abs(ns-test["estimate"]["mean"])<1e-11 and np==test["p"]
    pvals=[ip,np,rp];adj=holm(pvals)
    # Independently evaluate Holm's ordered step-down rule.
    perm=sorted(range(3),key=pvals.__getitem__);trial=[1.]*3;prev=0.
    for k,ii in enumerate(perm):prev=min(1.,max(prev,(3-k)*pvals[ii]));trial[ii]=prev
    assert max(abs(a-b) for a,b in zip(adj,trial))<1e-12
    confirm=phase==9 and records["phi"]["quartets"]>=128
    put(OUT/f"decisions_{phase}.json",dict(device=device,models=records,confirmatory=confirm,
        primary_passed=bool(confirm and records["phi"]["exact_p"]<=.05 and records["phi"]["delta"]>0),
        secondary=dict(zip(("interaction","four_word_Phi","residual_Phi"),[dict(p=p,holm=h,passed=bool(confirm and h<=.05)) for p,h in zip(pvals,adj)])),
        independent_template_difference=ne,primary_method="Direct coefficient multiplication, 16 explicit comparisons and shifted polynomial recursion.",
        independent_secondary_method="Paired sums, explicit residual coefficient matrices, within-group four-word dyad products and independent Holm recursion."))