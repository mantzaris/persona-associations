"""Reconstruct every primary family from raw absolute log probabilities by explicit QR projection."""
import argparse
import fcntl
import sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "src"), str(root / ".local/python")]
from persona_associations.device import isolate


def reconstruct(compare):
    import torch
    from phase2.common import OUT, GPU, SEED, atomic_json, json_at, read_rows
    from phase2.blocks import load_arrays, unit_path, metadata_path

    registry = json_at(OUT/"materials.json")
    subjects = ("qwen", "phi")
    anchors = json_at(OUT/"freeze.json")["anchors"]
    families = [f["id"] for f in registry if f["split"] == "evaluate"]
    rows, cols = torch.where(~torch.eye(32, device=GPU, dtype=torch.bool))
    one = torch.ones(len(rows), 1, device=GPU, dtype=torch.double)
    design = torch.cat([one, torch.nn.functional.one_hot(rows,32)[:,1:],
                        torch.nn.functional.one_hot(cols,32)[:,1:]], dim=1)
    q, _ = torch.linalg.qr(design, mode="reduced")
    stats = {}
    stored = read_rows(OUT/"family_estimates.csv") if compare else []
    findings = json_at(OUT/"findings.json") if compare else {}
    for subject in subjects:
        estimates, include = [], []
        for family in families:
            blocks, eligible = [], []
            for anchor in anchors:
                keys = ["base1","relation1","order1","base2","relation2","order2"]
                logs = torch.stack([load_arrays(unit_path(subject,family,anchor,v))["logp"][rows,cols] for v in keys]).double()
                y = logs.T
                residuals = (y - q @ (q.T @ y)).T
                relation = (residuals[1]-residuals[0]) @ (residuals[4]-residuals[3])
                order = (residuals[2]-residuals[0]) @ (residuals[5]-residuals[3])
                blocks.append((relation-order)/len(rows))
                observations = json_at(metadata_path(subject,family,anchor))["observations"].values()
                a = [v["anchor"] for v in observations]
                eligible.append(all(v["ids"] == v["canonical"] and v["terminated"] for v in a)
                                and all(len({v[field] for v in a}) == 1 for field in ("question_offset","answer_offset")))
            estimates.append(torch.stack(blocks).mean())
            include.append(all(eligible))
        values = torch.stack(estimates)
        natural = torch.tensor(include, device=GPU, dtype=torch.bool)
        summary = {}
        for population, x in (("natural",values[natural]),("supplied",values)):
            rng = torch.Generator(device=GPU).manual_seed(SEED)
            draws = torch.randint(len(x),(10000,len(x)),device=GPU,generator=rng)
            endpoints = x[draws].mean(1).quantile(x.new_tensor([.025,.975])).tolist()
            result = dict(n=len(x), mean=float(x.mean()), lo=endpoints[0], hi=endpoints[1])
            if compare:
                target = findings["models"][subject]["estimates"][population]["D"]
                assert target["n"] == result["n"] and all(abs(target[j]-result[j]) < 1e-10 for j in ("mean","lo","hi"))
            summary[population] = result
        if compare:
            targets = {r["family"]:r for r in stored if r["model"] == subject}
            assert all((targets[f]["natural"] == "True") == inc for f,inc in zip(families,include))
            target = values.new_tensor([float(targets[f]["D"]) for f in families])
            summary["max_abs_family_error"] = float((values-target).abs().max())
            assert summary["max_abs_family_error"] < 1e-10
        stats[subject] = summary
    print(stats, flush=True)
    if compare:
        atomic_json(OUT/"primary_reconstruction.json",dict(method="full dummy-coded QR, all six histories and both anchors",models=stats))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true")
    with (root/".local/ada.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        isolate()
        import torch
        with torch.inference_mode():
            reconstruct(parser.parse_args().compare)
