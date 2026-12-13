"""Independent KV-branch complete-word audit on a fixed held-out subset."""
import fcntl
import json
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root/"src"),str(root/".local/python")]
from persona_associations.device import isolate
def run(mode):
    import torch
    from phase2.common import OUT,json_at,write_rows,atomic_json
    from phase2.materials import ANCHORS
    from phase2.acquire import complete
    from phase2.reader import Model
    from phase2.blocks import load_arrays,unit_path,checkpoint
    from phase2.statistics import interval
    from persona_associations.graphs import residual,offdiag
    from persona_associations.wordnet import measure_words
    class CachedReader(Model):
        def probe(self,history,text,carrier=False):
            assert not carrier
            return self.prompt(history,text)
    registry={f["id"]:f for f in json_at(OUT/"materials.json")}
    ai=json_at(OUT/"freeze.json")["anchors"][0];words=json_at(OUT/"panel.json")[:32]
    ids=("E16","E23","E30","E37");keys=("base1","relation1","order1","base2","relation2","order2")
    def destination(m,fid):return OUT/"cached_replay"/m/(fid+".npz")
    if mode!="summarize":
        reader=CachedReader(mode)
        for fid in ids:
            path=destination(mode,fid)
            if path.exists():continue
            f=registry[fid];mats=[]
            for key in keys:
                h=complete(f["versions"][key],*ANCHORS[ai])
                mats.append(measure_words(reader,h,words).float())
            checkpoint(path,logp=torch.stack(mats))
            print(mode,"independent KV replay",fid,flush=True)
        return
    records=[]
    for m in ("qwen","phi"):
        for fid in ids:
            cache=load_arrays(destination(m,fid))["logp"]
            pack=torch.stack([load_arrays(unit_path(m,fid,ai,key))["logp"][:32,:32] for key in keys])
            mask=offdiag(32);values={}
            for label,x in (("cached",cache),("packed",pack)):
                r=residual(x).reshape(2,3,32,32);d=r[:,1:]-r[:,:1];t=(d[0]*d[1])[:,mask].mean(1)
                values[label]=float(t[0]-t[1])
            err=(cache.double()-pack).abs()[:,mask]
            records.append(dict(model=m,family=fid,anchor=ai,cached_D=values["cached"],packed_D=values["packed"],difference=values["cached"]-values["packed"],mean_abs_log_error=float(err.mean()),max_abs_log_error=float(err.max())))
    write_rows(OUT/"cached_replay.csv",records)
    atomic_json(OUT/"cached_replay_summary.json",{m:{field:interval([r[field] for r in records if r["model"]==m]) for field in ("cached_D","packed_D","difference","mean_abs_log_error")} for m in ("qwen","phi")})
if __name__=="__main__":
    with (root/".local/ada.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);isolate()
        import torch
        with torch.inference_mode():run(sys.argv[1])
