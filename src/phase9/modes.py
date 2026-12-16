"""Variance, repeatability and localization of collective association modes."""
from .cohort import *
from phase8.coupling import corr,normalized,edges,remove_stratum,covars

K=24
def canonical(rows):
    s=rows[arange(len(rows)),rows.abs().argmax(1)].sign()
    return rows*torch.where(s==0,1.,s)[:,None]

def basis(x):
    z=x-x.mean(0,keepdim=True);n=len(z);a,b=z.unbind(1)
    q,_=torch.linalg.qr(torch.cat([a,b]).T,mode="reduced")
    a,b=a@q,b@q
    W=(a.T@a+b.T@b)/(2*(n-1));C=(a.T@b+b.T@a)/(2*(n-1))
    w,wp=torch.linalg.eigh(W);c,cp=torch.linalg.eigh(C)
    ww=w.flip(0).clamp_min(0);vv=canonical(wp.flip(1)[:,:K].T@q.T)
    cc=c.flip(0);cv=canonical(cp.flip(1)[:,:K].T@q.T)
    lam=.05*w.clamp_min(0).sum()/max(1,len(w)-2)
    inv=(wp*(w.clamp_min(0)+lam).rsqrt())@wp.T
    eta,u=torch.linalg.eigh(inv@C@inv);rv=canonical(unit((inv@u.flip(1)[:,:K]).T@q.T))
    cross=a.T@b/(n-1);lu,sv,rh=torch.linalg.svd(cross,full_matrices=False)
    sign=(lu.T[:K]@q.T);sg=sign[arange(K),sign.abs().argmax(1)].sign()
    raw=x.flatten(0,1);val,uc=torch.linalg.eigh(raw@raw.T)
    pcs=canonical((uc.flip(1)[:,:K].T@raw)/val.flip(0)[:K].clamp_min(1e-24).sqrt()[:,None])
    return dict(mean=x.mean(0),variance=ww,cross=cc,generalized=eta.flip(0),singular=sv,
        pc=vv,repro=cv,ratio=rv,svd_left=(lu[:,:K].T@q.T)*sg[:,None],svd_right=(rh[:K]@q.T)*sg[:,None],
        uncentered=pcs), (q,a,b)

def spectrum(v):
    v=v.clamp_min(0).sort(descending=True).values;prob=v/v.sum().clamp_min(1e-40)
    entropy=-torch.special.xlogy(prob,prob.clamp_min(1e-40)).sum()
    return dict(participation=float(1/prob.square().sum()),entropy=float(entropy),entropy_rank=float(entropy.exp()),
                fractions=[float(prob[:k].sum()) for k in (1,4,8,16,24)],positive_rank=int((v>v.max()*1e-9).sum()))

def shuffle(group,count,gen):
    ix=arange(len(group)).expand(count,-1).clone()
    for g in group.unique():
        ids=arange(len(group))[group==g]
        ix[:,ids]=ids[torch.rand(count,len(ids),device=GPU,generator=gen).argsort(1)]
    return ix

def nulls(x,aux,group):
    q,a,b=aux;n=len(a);gen=rng(1110);curves=[];iprs=[];scree=[]
    for p in shuffle(group,96,gen):
        cross=a.T@b[p];v,u=torch.linalg.eigh((cross+cross.T)/(2*(n-1)))
        curves.append(v.flip(0)[:K]);vec=u[:,-1]@q.T;iprs.append(vec.pow(4).sum())
    # Independently exchange families for each entire cue row within schedule. Keep both
    # wordings of the row together, all 64 response entries, row mass, zeros and coverage.
    z=x.unflatten(-1,(64,64))
    for _ in range(32):
        idx=shuffle(group,64,gen).T
        j=arange(64).expand(n,-1)
        t=z.permute(0,2,1,3)[idx,j].transpose(1,2).flatten(2)
        t=(t-t.mean(0)).flatten(0,1)
        vals=torch.linalg.eigvalsh(t@t.T/(2*(n-1))).flip(0)[:K]
        scree.append(vals)
    quant=lambda v:torch.stack(v).quantile(tensor([.025,.5,.975]),dim=0).tolist()
    return dict(permuted_cross=quant(curves),cue_exchange_variance=quant(scree),
                null_leading_ipr=quant(iprs),cross_draws=96,cue_draws=32)

def fit_models(device):
    allstats={};sem=load_arrays(OUT/"semantic.npz")
    for m in MODELS:
        fs,law=full(m,6);x=contrast(law).flatten(2)
        book,aux=basis(x)
        cov=covars(law,fs);amplitudes=(x-book["mean"])@book["repro"][:8].T
        z=cov.flatten(0,1);mu=z.mean(0);sd=z.std(0).clamp_min(1e-7);z=(z-mu)/sd
        book.update(feature_center=mu,feature_scale=sd,
            feature_coef=torch.linalg.solve(z.T@z+.1*len(z)*eye(z.shape[1]),z.T@amplitudes.flatten(0,1)),
            amplitude_scale=amplitudes.flatten(0,1).std(0))
        roots=refs(m)["a"][:64,:64];ids=arange(4096);i=ids//64;j=ids%64
        desc={"neutral_log":roots.flatten().clamp_min(1e-28).log(),"self":(i==j).double(),
              "lexical_cosine":sem["word_cosine"][i,j],"target_frequency":sem["logfreq"][j],
              "target_concreteness":sem["concrete"][j],"cue_polysemy":sem["senses"][i],
              "target_polysemy":sem["senses"][j],"cue_strength":roots.sum(1)[i],"target_strength":roots.sum(0)[j]}
        rows=[]
        for family in ("pc","repro","ratio"):
            for k,v in enumerate(book[family][:8]):
                rows.append(dict(method=family,mode=k+1,ipr=float(v.pow(4).sum()),participating_cells=float(1/v.pow(4).sum()),
                    positive_energy=float(v[v>0].square().sum()),loadings={key:{"signed":float(corr(v,z)),"magnitude":float(corr(v.abs(),z))} for key,z in desc.items()},
                    positive=v.argsort(descending=True)[:12].tolist(),negative=v.argsort()[:12].tolist()))
        checkpoint(OUT/"modes"/(m+".npz"),**book)
        allstats[m]=dict(families=len(fs),variance=spectrum(book["variance"]),positive_cross=spectrum(book["cross"]),
            negative_cross=spectrum(-book["cross"]),singular=spectrum(book["singular"]),nulls=nulls(x,aux,strata(fs,6)),
            scree={k:book[k][:K].tolist() for k in ("variance","cross","generalized","singular")},
            interpretation=rows)
    put(OUT/"mode_training.json",dict(device=device,models=allstats,training_phase=6,
        covariates=["coverage","coarse_entropy","self_mass","dominant_probability","concentration","maximum_complement","text_words","text_characters","lexical_overlap","unique_words"]))

def angular(a,b,k):
    qa=torch.linalg.qr(a[:k].T).Q;qb=torch.linalg.qr(b[:k].T).Q
    sv=torch.linalg.svdvals(qa.T@qb).clamp(0,1)
    return dict(angles_degrees=torch.rad2deg(sv.acos()).tolist(),mean_squared_overlap=float(sv.square().mean()))

def evaluate(m,phase):
    fs,law=full(m,phase);x=contrast(law).flatten(2);b=load_arrays(OUT/"modes"/(m+".npz"))
    local,_=basis(x);group=strata(fs,phase);kmax=min(K,len(x)-1)
    descriptive={};tests=[];ranks=[]
    def block_means(v):return torch.stack([v[group==g].mean() for g in group.unique()])
    for name in ("pc","repro","ratio","svd"):
        v1=b["svd_left"] if name=="svd" else b[name];v2=b["svd_right"] if name=="svd" else v1
        a=(x[:,0]-b["mean"][0])@v1.T;c=(x[:,1]-b["mean"][1])@v2.T
        scores=remove_stratum(torch.stack([a,c],1),group);a,c=scores.unbind(1)
        den=(a.square().sum(0)*c.square().sum(0)).sqrt().clamp_min(1e-30)
        rep=(a*c).sum(0)/den
        if name=="repro":
            gen=rng(1140);ex=torch.zeros_like(rep)
            for j in range(0,8191,128):
                ix=shuffle(group,min(128,8191-j),gen)
                perm=(a[None]*c[ix]).sum(1)/den
                ex+=(perm>=rep-1e-12).sum(0)
            tests=[dict(model=m,mode=j+1,r=float(rep[j]),p=float((ex[j]+1)/8192)) for j in range(kmax)]
        vec=local["svd_left"] if name=="svd" else local[name]
        descriptive[name]=dict(repeatability=rep.tolist(),angles={str(k):angular(v1,vec,k) for k in (1,4,8,16) if k<=kmax})
        for k in (1,2,4,8,16,24):
            A=(x[:,0]-b["mean"][0])@v1[:k].T;B=(x[:,1]-b["mean"][1])@v2[:k].T
            ranks.append(dict(model=m,method=name,rank=k,orientation=ci(block_means(orient((A*B).sum(1))),299+k),
                paired_cosine=ci(block_means(cos(A,B)),315+k),mean_cross_energy=float((A*B).sum(1).mean())))
    f0,p0=full(m,6);train=contrast(p0).flatten(2);nodes=load_arrays(V8/"coupling"/(m+".npz"))["nodes"]
    i,j,dis=edges(nodes,None);ablate=[]
    for method in ("centered_PC","uncentered_PC","reproducible"):
        vs=b[{"centered_PC":"pc","uncentered_PC":"uncentered","reproducible":"repro"}[method]]
        for k in (0,1,2,4,8,16,24):
            def metric(t):return normalized((t-(t@vs[:k].T)@vs[:k])[:,:,nodes])[i[dis],j[dis]]
            ablate.append(dict(method=method,removed=k,profile_correlation=float(corr(metric(train),metric(x)))))
    h=covars(law,fs)
    projected=((x-b["mean"])@b["repro"][:8].T)
    predicted=((h-b["feature_center"])/b["feature_scale"])@b["feature_coef"]
    associations={}
    for k in range(8):
        y=projected[:,:,k].flatten();yp=predicted[:,:,k].flatten()
        associations[str(k+1)]=dict(descriptor_prediction_r=float(corr(yp,y)),
            held_R2=float(1-(y-yp).square().sum()/y.square().sum().clamp_min(1e-30)),
            descriptor_correlations=[float(corr(h[:,:,c].flatten(),y)) for c in range(h.shape[-1])])
    other=next(name for name in MODELS if name!=m)
    transferred=load_arrays(OUT/"modes"/(other+".npz"))["repro"]
    amps=remove_stratum((x-b["mean"])@transferred.T,group);a1,a2=amps.unbind(1)
    foreign=dict(source_checkpoint=other,within_group_rewrite_r=((a1*a2).sum(0)/(a1.square().sum(0)*a2.square().sum(0)).sqrt().clamp_min(1e-30)).tolist(),
        angles={str(k):angular(transferred,local["repro"],k) for k in (1,4,8,16)})
    raw=(law[:,::2]-law[:,1::2]).flatten(2);br,_=basis(raw)
    return dict(n=len(fs),methods=descriptive,ablation=ablate,controlled_amplitude=associations,other_checkpoint_transfer=foreign,
        raw_probability_vs_root_angles={str(k):angular(local["repro"],br["repro"],k) for k in (1,4,8)},
        local_variance=spectrum(local["variance"]),local_positive_cross=spectrum(local["cross"])),tests,ranks


def run(args,device):
    if args==["fit"]:return fit_models(device)
    phase=int(args[0]); models={};tests=[];ranks=[]
    for m in MODELS:
        models[m],t,r=evaluate(m,phase);tests+=t;ranks+=r
    for v,h in zip(tests,holm([v["p"] for v in tests])):v["holm"]=h
    cross={}
    for k in (1,4,8,16):
        v=[load_arrays(OUT/"modes"/(m+".npz"))["repro"] for m in MODELS];cross[str(k)]=angular(*v,k)
    table("mode_reliability_"+str(phase),tests);table("mode_rank_"+str(phase),[dict(model=r["model"],method=r["method"],rank=r["rank"],accuracy=r["orientation"]["mean"],cosine=r["paired_cosine"]["mean"],cross_energy=r["mean_cross_energy"]) for r in ranks])
    put(OUT/("mode_evaluation_"+str(phase)+".json"),dict(device=device,models=models,cross_checkpoint_discovery_angles=cross,
        confirmed_exploratory_modes={m:[r["mode"] for r in tests if r["model"]==m and r["holm"]<=.05] for m in MODELS},
        multiplicity="48 preselected positive cross-wording directions per cohort across the two checkpoints, separate exploratory Holm family. Deflation uses the training axes and preserves the original operator convention."))
