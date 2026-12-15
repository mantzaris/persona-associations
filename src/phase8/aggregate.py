"""All-pair description and a separate omnibus within-schedule replication test."""
from .coupling import *


def globals_for(m):
    f,p,b=archive(m,6);u,q,k=archive(m,7)
    g1=strata_ids([a for a,t in zip(f,b.tolist()) if t]);g2=strata_ids([a for a,t in zip(u,k.tolist()) if t])
    return contrast(p[b]).flatten(2),contrast(q[k]).flatten(2),g1,g2


def all_pairs(x,y,g1,g2):
    n=4096
    # Compute every undirected pair exactly once. Retain only sufficient sums for pattern correlations.
    results={}
    for label,xx,yy in (("mixed",standard(x),standard(y)),("within_schedule",remove_stratum(x,g1),remove_stratum(y,g2))):
        xx=xx/scale_from(xx);yy=yy/scale_from(yy)
        sums=xx.new_zeros(3,6);allidx=arange(n)
        for ii in allidx.split(128):
            a=(xx[:,0,ii].T@xx[:,1]+xx[:,1,ii].T@xx[:,0])/(2*(len(xx)-1))
            b=(yy[:,0,ii].T@yy[:,1]+yy[:,1,ii].T@yy[:,0])/(2*(len(yy)-1))
            i,j=ii[:,None],allidx[None,:]
            valid=i<j
            no=(i//64!=j//64)&(i//64!=j%64)&(i%64!=j//64)&(i%64!=j%64)
            for k,mask in enumerate((valid,valid&no,valid&~no)):
                l,r=a[mask],b[mask]
                sums[k]+=torch.stack((mask.sum(),l.sum(),r.sum(),l.square().sum(),r.square().sum(),(l*r).sum()))
        rows=[]
        for tag,(count,sa,sb,aa,bb,ab) in zip(("all","four_word_sets_disjoint","shared_endpoint"),sums):
            value=(ab-sa*sb/count)/((aa-sa.square()/count)*(bb-sb.square()/count)).sqrt().clamp_min(1e-80)
            rows.append(dict(pair_class=tag,count=int(count),historical_profile_correlation=float(value)))
        assert rows[0]["count"]==n*(n-1)//2
        results[label]=rows
    return results


def omnibus(x,y,g1,g2,nodes,seed):
    z=remove_stratum(x[:,:,nodes],g1);h=remove_stratum(y[:,:,nodes],g2)
    s=scale_from(z)
    z=z/s;h=h/s
    c=moments(z)[0]
    a,b=nodes[:,None],nodes[None,:]
    keep=(a//64!=a%64)&(b//64!=b%64)&(a//64!=b//64)&(a//64!=b%64)&(a%64!=b//64)&(a%64!=b%64)
    w=c*keep
    w=w/w.norm().clamp_min(1e-80)
    # Each target family contributes one centered bilinear response. Avoid treating pairs as replicates.
    mat=(h[:,0]@w)@h[:,1].T
    score=mat.diagonal()
    group=[arange(len(h))[g2==v] for v in g2.unique()]
    gen=rng(seed);exceed=0;nperm=8191
    for ix in range(0,nperm,256):
        k=min(256,nperm-ix);idx=arange(len(h)).expand(k,-1).clone()
        for v in group:idx[:,v]=v[torch.rand(k,len(v),device=GPU,generator=gen).argsort(1)]
        exceed+=int((mat[arange(len(h)),idx].mean(1)>=score.mean()-1e-13).sum())
    return dict(families=len(h),mean=interval(score,908),p=(1+exceed)/(nperm+1),permutations=nperm,
                support=int(keep.sum())//2,training_norm=float(c[keep].norm()))


def run(args,device):
    records={};data={}
    for m in MODELS:
        x,y,g1,g2=globals_for(m);data[m]=(x,y,g1,g2)
        nodes=load_arrays(OUT/"coupling"/(m+".npz"))["nodes"]
        whole=all_pairs(x,y,g1,g2)
        f,p,b=archive(m,6);u,q,k=archive(m,7)
        f=[v for v,i in zip(f,b.tolist()) if i];u=[v for v,i in zip(u,k.tolist()) if i]
        h,j=covars(p[b],f),covars(q[k],u)
        a=refs(m)["a"][:64,:64]
        tests={}
        for kind in ("raw","joint"):
            xx,yy=nuisance(x,y,h,j,a,kind)
            tests[kind]=omnibus(xx,yy,g1,g2,nodes,907+MODELS.index(m))
        records[m]=dict(all_pairs=whole,omnibus=tests)
    adjusted=holm([x["p"] for r in records.values() for x in r["omnibus"].values()])
    for x,p in zip([v for r in records.values() for v in r["omnibus"].values()],adjusted):x["holm_four_exploratory"]=p
    # Compare corresponding named edge pairs on both checkpoints, with the node set fixed by Qwen discovery only.
    panel=load_arrays(OUT/"coupling/qwen.npz")["nodes"];cs=[]
    for m in MODELS:
        x,y,g1,g2=data[m]
        cs.append(normalized(remove_stratum(y[:,:,panel],g2)))
    i,j,dis=edges(panel,None)
    cross=float(corr(cs[0][i[dis],j[dis]],cs[1][i[dis],j[dis]]))
    put(OUT/"aggregate.json",dict(device=device,models=records,cross_model_within_schedule_correlation=cross,
        definition="Exploratory omnibus tests apply a Phase 6 within-schedule coupling template to independent Phase 7 families. All selected template pairs exclude self-associations and shared concepts. The null breaks family pairing across rewrites only within historical schedule strata. The result supports or rejects aggregate reproducibility, not any individual link."))
    print({m:records[m]["omnibus"] for m in MODELS},flush=True)
