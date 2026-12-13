"""Grouped low-rank ridge models on signed A-minus-B contrasts."""
import torch

GRID=(.1,1.,10.,100.)
KINDS=("answer","simple","graph","extended","answer_components")


def components(train,test,k=2):
    """Uncentered axes preserve the sign symmetry of a randomized contrast."""
    u,s,_=torch.linalg.svd(train,full_matrices=False)
    use=min(k,s.numel())
    v=(train.T@u[:,:use])/s[:use].clamp_min(1e-10)
    return train@v,test@v


def design(train,test,kind):
    ta,te=[],[]
    def col(name):
        ta.append(train[name]); te.append(test[name])
    if kind=="answer":
        col("direction")
    else:
        col("basic"); col("direction")
        a,b=components(train["pool"],test["pool"])
        ta.append(a);te.append(b)
        if kind in ("graph","extended"):
            if kind=="extended":
                col("gq")
                a,b=components(train["network"],test["network"])
                ta.append(a);te.append(b)
            col("q")  # nonnegative coefficient
        if kind=="answer_components":
            a,b=components(train["state"],test["state"])
            ta.append(a);te.append(b)
    x,z=torch.cat(ta,1),torch.cat(te,1)
    scale=x.square().mean(0).sqrt().clamp_min(1e-8)
    return x/scale,z/scale


def ridge(x,y,alpha,constrained):
    eye=torch.eye(x.shape[1],device=x.device,dtype=x.dtype)
    w=torch.linalg.solve(x.T@x+alpha*eye,x.T@y)
    if constrained and w[-1]<0:
        w[-1]=0
        if x.shape[1]>1:
            u=x[:,:-1]
            w[:-1]=torch.linalg.solve(u.T@u+alpha*eye[:-1,:-1],u.T@y)
        # KKT derivative in the feasible direction is nonnegative.
        assert x[:,-1]@(x@w-y)>-1e-7
    return w


def stack(rows):
    keys=("direction","basic","pool","q","gq","network","state")
    data={k:torch.cat([r[k] for r in rows]).double() for k in keys}
    data["y"]=torch.cat([r["y"] for r in rows]).double()
    return data


def subset(data,mask):
    return {k:v[mask] for k,v in data.items()}


def fit(train_rows,test_rows):
    if len({r["pair"] for r in train_rows})<3 or not test_rows:
        return None
    train,test=stack(train_rows),stack(test_rows)
    pairs=list(dict.fromkeys(r["pair"] for r in train_rows))
    folds=torch.tensor([pairs.index(r["pair"])%min(4,len(pairs)) for r in train_rows for _ in range(2)],device=train["y"].device)
    preds={"zero":torch.zeros_like(test["y"])}
    oof={"zero":torch.zeros_like(train["y"])}
    calibration={}
    for kind in KINDS:
        constrained=kind in ("graph","extended")
        cv=torch.empty(len(GRID),len(folds),device=folds.device,dtype=torch.double)
        for f in folds.unique():
            keep=folds!=f
            a,b=subset(train,keep),subset(train,~keep)
            x,z=design(a,b,kind)
            for j,alpha in enumerate(GRID):
                cv[j,~keep]=z@ridge(x,a["y"],alpha,constrained)
        j=int((cv-train["y"]).square().mean(1).argmin())
        x,z=design(train,test,kind)
        w=ridge(x,train["y"],GRID[j],constrained)
        preds[kind]=z@w; oof[kind]=cv[j]
        calibration[kind]=dict(alpha=GRID[j],dimensions=len(w),coefficients=w.tolist(),cv_mse=float((cv[j]-train["y"]).square().mean()))
    return preds,oof,calibration
