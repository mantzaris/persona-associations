"""Ordinary word networks and covariance networks whose nodes are directed associations."""
from .cohort import *
from .modes import canonical
from phase8.coupling import nuisance,covars,moments,scale_from,remove_stratum,corr,groups_from,edges,normalized
from phase8.template_generalization import coordinates4
from phase7.common import adjusted_rand,onehot

def conditioned(tr,held,train,fs,p,q,phase,m):
    x,y=nuisance(tr,held,covars(p,train),covars(q,fs),refs(m)["a"][:64,:64],"joint")
    return remove_stratum(x,strata(train,6)),remove_stratum(y,strata(fs,phase))

def partial(z):
    _,w=moments(z)
    precision=torch.linalg.inv(w+.30*eye(len(w)))
    return -precision/(precision.diagonal()[:,None]*precision.diagonal()[None,:]).sqrt()

def summary(c,d,nodes,static,semantic,nprob,variance,seed):
    u,v,dis=edges(nodes,None);e1,e2=coordinates4(nodes)
    def stats(a):
        a=a.clone();a.fill_diagonal_(0)
        magnitude=a.abs();s=magnitude.sum(1).clamp_min(1e-25)
        groups=groups_from(a,8);mem=onehot(groups,8)
        participation=1-((magnitude@mem)/s[:,None]).square().sum(1)
        vals,vec=torch.linalg.eigh(a);coef=vals.abs()/vals.abs().sum().clamp_min(1e-30)
        core=s>=s.quantile(.8)
        return dict(pos=float(a.clamp_min(0).sum()/2),neg=float((-a).clamp_min(0).sum()/2),
             participation=float(participation.mean()),signed_role_agreement=float(adjusted_rand(groups,static)),
             abs_within_role_share=float(magnitude[static[:,None]==static].sum()/magnitude.sum()),
             core_endpoint_fraction=float(s[core].sum()/s.sum()),top_spectral_fraction=float(coef.topk(4).values.sum()),
             spectral_participation=float(1/coef.square().sum()),leading_ipr=float(vec[:,vals.abs().argmax()].pow(4).sum())),s,groups
    sa,cs,cg=stats(c);sb,ds,dg=stats(d)
    av,bv=c[e1,e2],d[e1,e2]
    loc1,loc2=nodes//64,nodes%64
    def lex(i,j):return semantic[i,j]
    design=torch.stack([(nprob[e1]-nprob[e2]).abs(),(nprob[e1]+nprob[e2])/2,
          (variance[e1]-variance[e2]).abs(),variance[e1]+variance[e2],
          lex(loc1[e1],loc1[e2]),lex(loc2[e1],loc2[e2]),lex(loc1[e1],loc2[e2]),
          lex(loc2[e1],loc1[e2]),lex(loc1[e1],loc2[e1])+lex(loc1[e2],loc2[e2])],1)
    design=(design-design.mean(0))/design.std(0).clamp_min(1e-8)
    def corrected(v):
        v=v-v.mean();coef=torch.linalg.solve(design.T@design+.01*len(v)*eye(design.shape[1]),design.T@v)
        return v-design@coef
    z1,z2=corrected(av),corrected(bv)
    # Exchange association labels within bins of neutral probability, variance and self-status.
    def bins(v):return torch.bucketize(v.contiguous(),v.quantile(tensor([.33,.67])).contiguous())
    strata_=bins(nprob)*6+bins(variance)*2+(loc1==loc2).long();gen=rng(seed);null=[]
    for _ in range(96):
        ix=arange(len(nodes))
        for k in strata_.unique():
            ids=arange(len(nodes))[strata_==k];ix[ids]=ids[torch.randperm(len(ids),generator=gen,device=GPU)]
        null.append(corr(av,d[ix[e1],ix[e2]]))
    select=c[u,v].abs()>=c[u,v].abs().quantile(.95);held=d[u,v].abs()>=d[u,v].abs().quantile(.95)
    return dict(training=sa,held=sb,node_strength_r=float(corr(cs,ds)),community_ari=float(adjusted_rand(cg,dg)),
        proportion_strong_shared=float((held&select).sum()/select.sum()),sign_agreement_strong=float((c[u[select],v[select]].sign()==d[u[select],v[select]].sign()).double().mean()),
        disjoint_r=float(corr(av,bv)),adjusted_disjoint_r=float(corr(z1,z2)),neutral_variance_null=torch.stack(null).quantile(tensor([.025,.5,.975])).tolist(),
        shared_endpoint_r=float(corr(c[u[~dis],v[~dis]],d[u[~dis],v[~dis]])),possible_edges=len(u),four_distinct_edges=len(e1))

def census(a,b):
    # All 8,386,560 association pairs, streamed without storing a 4096-square network.
    def sides(x,scale):
        x=(x-x.mean(0))/scale
        return x[:,0],x[:,1]
    scale=scale_from(a);ax,ay=sides(a,scale);bx,by=sides(b,scale);idx=arange(4096)
    sums=ax.new_zeros(4,6)
    for chunk in idx.split(128):
        def cross(x,y):
            return (x[:,chunk].T@y+y[:,chunk].T@x)/(2*(len(x)-1))
        u,v=cross(ax,ay),cross(bx,by);i=chunk[:,None];j=idx[None,:];eligible=i<j
        shared=(i//64==j//64)|(i//64==j%64)|(i%64==j//64)|(i%64==j%64)
        four=(~shared)&(i//64!=i%64)&(j//64!=j%64)
        for row,mask in enumerate((eligible,eligible&four,eligible&shared,eligible&~shared&~four)):
            left=u[mask];right=v[mask]
            sums[row]+=torch.stack([mask.sum(),left.sum(),right.sum(),left.square().sum(),right.square().sum(),(left*right).sum()])
    out={}
    for name,stats in zip(("all","four_distinct","shared_endpoint","self_without_shared"),sums):
        n,l,r,ll,rr,lr=stats
        val=(lr-l*r/n)/((ll-l*l/n)*(rr-r*r/n)).clamp_min(1e-80).sqrt()
        out[name]=dict(pairs=int(n),profile_r=float(val))
    assert out["all"]["pairs"]==4096*4095//2 and out["four_distinct"]["pairs"]==64*63*62*61//2
    return out

def analyze(m,phase):
    tr,p=full(m,6);fs,q=full(m,phase);xx,yy=contrast(p).flatten(2),contrast(q).flatten(2)
    sem=load_arrays(OUT/"semantic.npz")["word_cosine"];ref=refs(m);book=load_arrays(V8/"coupling"/(m+".npz"));nodes=book["nodes"]
    x,y=conditioned(xx,yy,tr,fs,p,q,phase,m)
    # Estimate residual collective axes inside the adjusted training space.
    u=x.flatten(0,1);eig,vec=torch.linalg.eigh(u@u.T);rr=canonical((vec.flip(1)[:,:4].T@u)/eig.flip(0)[:4].clamp_min(1e-24).sqrt()[:,None])
    rtrain=x-(x@rr.T)@rr;rheld=y-(y@rr.T)@rr
    layers={};saved=dict(nodes=nodes,ordinary=ref["a"][:64,:64],mean_perturbation=yy.mean((0,1)).reshape(64,64),
        adjusted_axes=rr,ordinary_held=q.mean((0,1)),representative_perturbation=yy[0,0].reshape(64,64))
    for name,a,b in (("within_covariance",xx,yy),("cross_wording",xx,yy),("global_adjusted",x,y),("collective_residual",rtrain,rheld),("partial",rtrain,rheld)):
        ids=nodes[:64] if name=="partial" else nodes
        aa=a[:,:,ids];bb=b[:,:,ids];sd=scale_from(aa);aa=aa/sd;bb=bb/sd
        if name=="partial":c,d=partial(aa),partial(bb)
        else:
            k=int(name=="within_covariance");c=moments(aa)[k];d=moments(bb)[k]
        stat=ref["comm"].flatten().long();role=stat[ids//64]*(int(stat.max())+1)+stat[ids%64]
        layers[name]=summary(c,d,ids,role,sem,ref["a"][:64,:64].flatten()[ids].clamp_min(1e-30).log(),sd.log(),5401)
        saved[name+"_train"]=c;saved[name+"_held"]=d
    ordinary=saved["ordinary"];held=saved["ordinary_held"];ones=1-eye(64)
    ordinary=ordinary*ones;held=held*ones
    checkpoint(OUT/"network_matrices"/f"{phase}_{m}.npz",**saved)
    all_pairs={k:census(a,b) for k,a,b in (("cross_wording",xx,yy),("global_adjusted",x,y),("collective_residual",rtrain,rheld))}
    return dict(n_train=len(tr),n_held=len(fs),layers=layers,all_4096_nodes=all_pairs,ordinary=dict(
        cue_strength_r=float(corr(ordinary.sum(1),held.sum(1))),response_strength_r=float(corr(ordinary.sum(0),held.sum(0))),
        direction_asymmetry=float((held-held.T).abs().sum()/(2*held.abs().sum())),static_edge_r=float(corr(ordinary.flatten(),held.flatten()))))

def run(args,device):
    phase=int(args[0]);values={m:analyze(m,phase) for m in MODELS}
    put(OUT/f"networks_{phase}.json",dict(device=device,models=values,
        description="Word networks are directed. Covariance and regularized partial-correlation networks are signed and symmetric. Frozen 256-node and 64-node panels use all permitted pairs for inference. The displayed subset is labeled separately. Signed communities use embedding of absolute-eigenvalue-weighted spectral directions."))