"""Recover registered estimates from completed vector drawings and named examples from native records."""
import math
from xml.etree import ElementTree as ET

import numpy as np

from phase8_vector_checks import axis_scale, by_id, checked, path_points, read


def vertical_interval(axis, position, name, estimate, multiplier):
    point = by_id(axis, name+"-point").find(".//{*}use")
    interval = path_points(by_id(axis,name+"-interval").find(".//{*}path"))
    assert len(interval) == 2 and point is not None, name
    heights = [float(point.get("y")), interval[0][1], interval[1][1]]
    return [abs(pixel-position(estimate[key]*multiplier)) for pixel,key in zip(heights,("mean","lo","hi"),strict=True)]


def verify_vectors(root):
    fig=root/"figures/phase9"
    out=root/"results/ada_associations_v9"
    models=("qwen","phi")
    phases=(7,8,9)
    observed={p:read(out/f"predictions_{p}.json") for p in phases}
    result={}
    for name in ("replication","source_pairs","registered_decisions"):
        drawing=ET.parse(fig/(name+".svg"))
        if name=="replication":
            rows=[[(f"{m}-{p}-{k}",observed[p]["models"][m]["observers"]["sparse"][k],scale)
                   for m in models for p in phases] for k,scale in (("order_delta",100),("cosine_delta",1))]
        elif name=="source_pairs":
            rows=[[(f"{m}-{p}-{k}",observed[p]["models"][m]["observers"]["sparse"][k],100)
                   for p in phases for k in ("order_correct","order_incorrect")] for m in models]
        else:
            phi=observed[9]["models"]["phi"]
            rows=[
                [("phi",phi["observers"]["sparse"]["order_delta"],100),("paired",observed[9]["interaction"]["estimate"],100)],
                [(f"four-word-{p}",read(out/f"templates_{p}.json")["models"]["phi"]["joint"]["estimate"],1) for p in phases],
                [("residual-"+k,phi["residual"][k]["gain"],1) for k in ("global_low","ridge","rewired")],
            ]
        errors=[]
        for idx, items in enumerate(rows,1):
            axis=by_id(drawing,f"axes_{idx}")
            y=axis_scale(axis,"y")
            for key,estimate,multiplier in items:
                errors.extend(vertical_interval(axis,y,key,estimate,multiplier))
        result[name]=checked(errors)
    curves=read(out/"response_curves.json")["models"]
    drawing=ET.parse(fig/"response_curves.svg")
    errors=[]
    for idx,m in enumerate(models,1):
        axis=by_id(drawing,f"axes_{idx}")
        x=axis_scale(axis,"x")
        y=axis_scale(axis,"y")
        for a,b in (("banana","fruit"),("piano","music"),("river","water"),("memory","recall")):
            drawn=path_points(by_id(axis,f"{m}-{a}-{b}").find(".//{*}path"))
            for lag,value,(px,py) in zip((0,4,8,16),curves[m][a+" → "+b],drawn,strict=True):
                errors.extend((abs(px-x(lag)),abs(py-y(value["mean"]))))
    result["response_curves"]=checked(errors)
    return result


def verify_native_examples(root, atlas_text):
    out=root/"results/ada_associations_v9"
    examples=read(out/"examples.json")["models"]
    words=read(root/"results/ada_associations_v6/instrument.json")["cues"]
    text=" ".join(atlas_text.split())
    totals={"native_probability_values":0,"printed_named_rows":0,"source_route_values":0,"modal_sums":0}
    for model,cases in examples.items():
        for case in cases:
            with np.load(out/"core"/model/(case["id"]+".npz")) as raw:
                p=raw["p"]
            assert p.shape==(4,64,64)
            for item in [case,*case["named"]]:
                u,v=(words.index(label.strip()) for label in item["word"].split("→"))
                ab,ba=float(p[2,u,v]),float(p[3,u,v])
                assert (ab,ba)==(item["AB"],item["BA"])
                observed=math.sqrt(ab)-math.sqrt(ba)
                reported=item["observed"] if item is case else item["sqrt_change"]
                assert abs(observed-reported)<1e-12
                assert abs(observed-item["training_mean"]-sum(item["mode_terms"])-item["orthogonal_remainder"])<1e-12
                totals["native_probability_values"]+=2
                totals["modal_sums"]+=1
                if item is not case:
                    row=" ".join([item["word"],*(format(v,".6g") for v in (ab,ba,item["forecast"],observed))])
                    assert row in text,(model,case["id"],row)
                    totals["printed_named_rows"]+=1
            for route in case["routes"]:
                u,v=(words.index(label.strip()) for label in route["source"].split("→"))
                assert (float(p[0,u,v]),float(p[1,u,v]))==(route["source_AB"],route["source_BA"])
                totals["source_route_values"]+=2
            assert abs(sum(r["contribution"] for r in case["routes"])-case["predicted"])<1e-12
    return totals
