"""Whole-family intervals, discrete paired tests and prospective power on CUDA."""
from .common import *

def estimate(x,offset=0):
    x=x.double().flatten();n=len(x)
    if not n:return dict(n=0,mean=None,lo=None,hi=None,loo=None)
    ix=torch.randint(n,(CFG["bootstrap"],n),device=GPU,generator=generator(4300+offset))
    ci=x[ix].mean(1).quantile(tensor([.025,.975]))
    loo=(x.sum()-x)/(n-1) if n>1 else x
    return dict(n=n,mean=float(x.mean()),lo=float(ci[0]),hi=float(ci[1]),loo=[float(loo.min()),float(loo.max())])


def sign_tail(diff):
    twice=(2*diff).round().long()
    assert torch.allclose(twice.double(),2*diff) and int(twice.abs().max())<=2
    weights=twice[twice!=0].abs()
    # Under a random sign, each weight contributes either zero or itself to the positive mass.
    pmf=tensor([1.])
    for w in weights.tolist():
        pmf=(torch.nn.functional.pad(pmf,(0,w))+torch.nn.functional.pad(pmf,(w,0)))/2
    positive=int(twice.clamp_min(0).sum())
    return dict(p=float(pmf[positive:].sum().clamp_max(1)),positive=int((twice>0).sum()),
                negative=int((twice<0).sum()),ties=int((twice==0).sum()),
                half_discordance=int((weights==1).sum()),full_discordance=int((weights==2).sum()))


def holm(p):
    x=tensor(p);ix=x.argsort(stable=True)
    adjusted=(x[ix]*torch.arange(len(x),0,-1,device=GPU)).cummax(0).values.clamp_max(1)
    out=x.clone();out[ix]=adjusted
    return out.tolist()


def power():
    # Effects are accuracy gains. The probabilities of +1 and -1 differ by the gain.
    tables=[];g=generator(922)
    for n in (100,144,160,192,240,320):
        k=torch.arange(n+1,device=GPU,dtype=torch.double)
        tail=torch.full((n+1,n+1),1.,device=GPU,dtype=torch.double)
        for d in range(1,n+1):
            j=k[:d+1]
            pm=(torch.lgamma(tensor(d+1))-torch.lgamma(j+1)-torch.lgamma(d-j+1)-d*tensor(2.).log()).exp()
            tail[d,:d+1]=pm.flip(0).cumsum(0).flip(0)
        for discord in (.12,.25,.4):
            for gain in (.03,.06,.10):
                u=torch.rand(10000,n,device=GPU,generator=g,dtype=torch.double)
                wins=(u<(discord+gain)/2).sum(1);ds=(u<discord).sum(1)
                ok=(tail[ds,wins]<=.0125)&((2*wins-ds)/n>=.03)
                tables.append(dict(n=n,discordance=discord,gain=gain,power=float(ok.double().mean())))
    return tables
