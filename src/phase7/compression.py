"""Family-level matching after compressing a measured square, with train-only decoders."""
import math
from .common import *
from .observer import direction,stratified
from .inference import cohort
from phase6.graph import weights as cue_weights

def orth(z):
    values,vec=torch.linalg.eigh(z.T@z)
    use=values>values.max().clamp_min(1e-20)*1e-10
    return (z@vec[:,use])*values[use].rsqrt()

def kron(u,v):
    return torch.einsum("ia,jb->ijab",u,v).reshape(4096,-1)

def nmf_basis(x,r):
    # Each history supplies one nonnegative row. Rows and atoms are normalized during fitting.
    gen=rng(4100+r)
    h=torch.rand(r,x.shape[1],device=GPU,dtype=x.dtype,generator=gen)+.01
    w=torch.rand(len(x),r,device=GPU,dtype=x.dtype,generator=gen)+.01
    for _ in range(45):
        w*=((x@h.T)/(w@(h@h.T)).clamp_min(1e-18)).clamp_min(1e-18)
        h*=((w.T@x)/((w.T@w)@h).clamp_min(1e-18)).clamp_min(1e-18)
        length=h.norm(dim=1).clamp_min(1e-18)
        h/=length[:,None];w*=length
    return h.T.contiguous()

def encode_nonnegative(x,b):
    xh=x@b
    gram=b.T@b
    c=xh.clamp_min(1e-10)
    for _ in range(35):
        c=c*(xh/(c@gram).clamp_min(1e-18)).clamp_min(1e-18)
    return c

def setup(m):
    _,p,ok,sp=old(m)
    ref=load_arrays(V6/"calibration"/(m+".npz"))
    pop=load_arrays(OUT/"population"/(m+".npz"))
    z=p[ok&sp["train"],:,:,:64].sqrt().flatten(0,1).flatten(1)
    centered=z-z.mean(0)
    _,_,pca=torch.linalg.svd(centered,full_matrices=False)
    a=ref["a"]
    l,_,rt=torch.linalg.svd(a.sqrt())
    random=torch.randn(4096,256,device=GPU,dtype=a.dtype,generator=rng(711))
    random=torch.linalg.qr(random,mode="reduced")[0]
    for k in SIZES:
        dim=k*k
        for base in ("co_dc","co_uniform","tied_dc","mixed","spectral","nested"):
            key=base+"_"+str(k)
            u,v=pop[key+"_u"],pop[key+"_v"]
            # Dynamic co-block contrasts use a Euclidean square-root basis. An extra variant
            # attaches the neutral destination propensity used in the absolute probability fit.
            yield base,k,orth(kron(u,v)),128*(k-1) if base=="mixed" else 128
            if base=="co_dc":
                e=pop[key+"_e"].sum(0).sqrt()
                yield "propensity_block",k,orth(kron(u,v*e[:,None])),192
                for name,match in (("random_roles",False),("strength_random",True)):
                    uu=stratified(u,a.sum(1),501,match);vv=stratified(v,a.sum(0),1071,match)
                    yield name,k,orth(kron(uu,vv)),128
        se=onehot(cluster(unit(ref["emb"]),k,383),k)
        yield "semantic",k,orth(kron(se,se)),64
        yield "neutral_svd",k,kron(l[:,:k],rt[:k].T),128*k
        yield "pca",k,pca[:dim].T.contiguous(),4096*dim
        yield "random_projection",k,random[:,:dim].contiguous(),4096*dim
        yield "nmf",k,nmf_basis(z,dim),4096*dim

def cos(a,b):
    return (a*b).sum(-1)/(a.norm(dim=-1)*b.norm(dim=-1)).clamp_min(1e-100)

def linear_metrics(x,b,part,nmf=False):
    # x is families x 4 histories x 4096. All computations retain native conditional mass.
    d=x.unflatten(1,(2,2))
    d=d[:,:,0]-d[:,:,1]
    def project(observed,design,wanted):
        if nmf:
            z=encode_nonnegative(observed,design)@wanted.T
            z=z.unflatten(1,(2,2))
            return z[:,:,0]-z[:,:,1]
        reg=design.T@design
        lam=.0125*torch.diagonal(reg).mean().clamp_min(1e-8)
        w=torch.linalg.solve(reg+lam*torch.eye(len(reg),device=GPU),design.T)
        return (observed@w.T)@wanted.T
    if nmf:
        fitted=encode_nonnegative(x,b)@b.T
        fitted=fitted.unflatten(1,(2,2))
        fitted=fitted[:,:,0]-fitted[:,:,1]
    else:fitted=(d@b)@b.T
    target=d.flip(1)
    sq=(fitted-target).square().mean((1,2))
    mag=fitted.square().mean((1,2));same=cos(fitted,target).mean(1)
    dc=[];dl=[];de=[]
    ids=torch.arange(4096,device=GPU).reshape(64,64)
    for s,t in part:
        si,ti=ids[s].flatten(),ids[t].flatten()
        pred=project((x if nmf else d)[...,si],b[si],b[ti])
        y=target[...,ti]
        dc.append(cos(pred,y).mean(1));dl.append((pred-y).square().mean((1,2)));de.append(pred.square().mean((1,2)))
    return [(same,sq,mag),(torch.stack(dc).mean(0),torch.stack(dl).mean(0),torch.stack(de).mean(0))]

def full_metrics(x,ref,part):
    z=x.unflatten(1,(2,2));d=z[:,:,0]-z[:,:,1];y=d.flip(1)
    out=[(cos(d,y).mean(1),(d-y).square().mean((1,2)),d.square().mean((1,2)))]
    d=d.unflatten(-1,(64,64));y=y.unflatten(-1,(64,64))
    a=[];loss=[];en=[]
    for s,t in part:
        op=cue_weights("crossridge",ref,(s,t))
        pred=op@d[:,:,s];target=y[:,:,t]
        a.append(cos(pred.flatten(2),target.flatten(2)).mean(1))
        loss.append((pred-target).square().mean((1,2,3)));en.append(pred.square().mean((1,2,3)))
    out.append(tuple(torch.stack(v).mean(0) for v in (a,loss,en)))
    return out

def compare(scores,refsc,mask,train,seed,eps):
    c,loss,energy=scores;base=direction(refsc[0],eps)
    x=c[mask];acc=direction(x,eps);refa=base[mask]
    slopes=tensor([0.,.25,.5,1,2,4,8,12,16,24,32,48,64,96])
    beta=slopes[torch.nn.functional.softplus(-slopes[:,None]*c[train]).mean(1).argmin()]
    bits=torch.nn.functional.softplus(-beta*x)/math.log(2)
    boot=torch.randint(len(x),(10000,len(x)),device=GPU,generator=rng(405+seed))
    a=acc[boot].mean(1);b=refa[boot].mean(1)
    gain=(acc-refa)[boot].mean(1)
    quant=lambda t:t.quantile(tensor([.025,.975])).tolist()
    valid=float(b.quantile(.025))>.5
    ratio=(float((acc.mean()-.5)/(refa.mean()-.5)) if valid else None)
    pc=a.clamp(1e-12,1-1e-12)
    fa=1+(pc*pc.log2()+(1-pc)*(1-pc).log2());fa=torch.where(a>.5,fa,0.)
    point=acc.mean().clamp(1e-12,1-1e-12)
    flags=acc!=.5
    return dict(n=len(x),accuracy=float(acc.mean()),ci=quant(a),ties=int((~flags).sum()),
        conditional=float(acc[flags].mean()) if flags.any() else None,energy=float(energy[mask].mean()),
        cosine=float(x.mean()),mse=float(loss[mask].mean()),directional_scale=1.,tolerance=eps,
        trained_logistic_slope=float(beta),logloss_bits=float(bits.mean()),
        decoder_bits=float(1-bits.mean()),decoder_bits_ci=quant(1-bits[boot].mean(1)),
        fano_bits=float(1+point*point.log2()+(1-point)*(1-point).log2()) if point>.5 else 0.,fano_ci=quant(fa),
        paired_difference=float((acc-refa).mean()),difference_ci=quant(gain),lower_one_sided=float(gain.quantile(.05)),
        retained_excess=ratio,retention_ci=quant((a-.5)/(b-.5).clamp_min(1e-10)) if valid else None)

def model(m,stage):
    _,p,ok,sp=old(m)
    primary=stage=="fresh"
    if primary:
        q,eligible=cohort(m,"core",read(OUT/"design.json")["assigned"])
        p=torch.cat((p[...,:64],q[...,:64]));train=torch.cat((sp["train"]&ok,torch.zeros_like(eligible)))
        test=torch.cat((torch.zeros_like(ok),eligible))
    else:train=sp["train"]&ok;test=sp["test"]&ok
    raw=p[...,:64].flatten(2);sq=raw.sqrt()
    ref=load_arrays(V6/"calibration"/(m+".npz"))
    part=ref.get("parts")
    if part is None:
        from phase6.graph import partitions
        part=partitions(64)
    base=full_metrics(sq,ref,part)
    rows=[];eps=1e-9
    def add(name,k,cost,score,dims):
        for j,lane in enumerate(("same_cues","disjoint_cues_shared_responses")):
            rows.append(dict(model=m,cohort=stage,lane=lane,method=name,k=k,dynamic=dims,shared_entries=cost,
                cue_probes=64,training_families=int(train.sum()),**compare(score[j],base[j],test,train,j,eps)))
    add("full_sqrt",64,0,base,4096);add("full_probability",64,0,full_metrics(raw,ref,part),4096)
    for name,k,b,cost in setup(m):
        add(name,k,cost,linear_metrics(sq,b,part,name=="nmf"),b.shape[1])
    return rows

def run(args,device):
    stage=args[0] if args else "archive"
    rows=[]
    for m in MODELS:rows+=model(m,stage)
    rows_csv("compression_"+stage+".csv",rows)
    put(OUT/("compression_"+stage+".json"),dict(device=device,rows=rows,margin=.05,primary_representation="co_dc",primary_k=8,
        criterion="Same-cue paired one-sided 95% bootstrap lower accuracy difference at least minus 0.05. Exploratory secondary inference outside the four tests."))
