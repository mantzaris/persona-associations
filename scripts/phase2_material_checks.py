"""Record both tokenizations and displacement distances without model inference."""
import re
import sys
from collections import Counter
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/"src"))
from transformers import AutoTokenizer
from phase2.materials import format_prompt,ANCHORS
from phase2.common import OUT,json_at,write_rows
reg=json_at(OUT/"materials.json");words=json_at(OUT/"panel.json")
rows=[]
for model,folder in (("qwen","7B"),("phi","phi-review")):
    tok=AutoTokenizer.from_pretrained(root/".local/models"/folder,local_files_only=True)
    for f in reg:
        for v in "12":
            histories=[f["versions"][arm+v] for arm in ("base","relation","order")]
            sentences=[" ".join(msg["content"] for msg in h) for h in histories]
            bags=[Counter(re.findall(r"[a-z]+",s.lower())) for s in sentences]
            codes=[format_prompt(tok,h+[dict(role="user",content=ANCHORS[3][0])]) for h in histories]
            assert bags[0]==bags[1]==bags[2] and Counter(codes[0])==Counter(codes[1])==Counter(codes[2])
            positions=[[i for i,(a,b) in enumerate(zip(codes[0],x)) if a!=b] for x in codes[1:]]
            distances=[p[1]-p[0] for p in positions]
            assert all(len(p)==2 for p in positions) and distances[0]==distances[1]
            rows.append(dict(model=model,family=f["id"],split=f["split"],rewrite=v,words=sum(bags[0].values()),
                answer_offset=len(codes[0]),word_bag_identical=True,token_bag_identical=True,relation_positions=str(positions[0]),order_positions=str(positions[1]),
                relation_token_gap=distances[0],order_token_gap=distances[1],**{"literal_overlap_"+str(m):" ".join(sorted(set(bags[0])&set(words[:m]))) for m in (32,64,128,256)}))
write_rows(OUT/"material_checks.csv",rows)
print("Verified exact token bags, two moved names, and equal token displacement in",len(rows),"model-family-rewrite conditions.")
