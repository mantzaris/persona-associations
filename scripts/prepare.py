"""Download only official pinned assets or emit a compact blinded rating inventory."""
import argparse
import csv
import json
import os
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from persona_associations.io import settings
from persona_associations.stimuli import BANK,panel

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["models","review"])
    a=p.parse_args()
    if a.action=="models":
        os.environ.setdefault("HF_HOME",str(ROOT/".local/hub"))
        from huggingface_hub import snapshot_download
        for name,sha in settings()["reviewers"].items():
            folder=ROOT/".local/models"/("qwen-review" if name.startswith("Qwen/") else "phi-review")
            meta=json.loads((ROOT/"configs/reviewer_files.json").read_text())[name]
            from persona_associations.io import file_hash
            if not all((folder/f).exists() and file_hash(folder/f)==v for f,v in meta["sha256"].items()):
                snapshot_download(name,revision=sha,local_dir=folder,allow_patterns=["*.json","*.safetensors","merges.txt","*.model"],max_workers=3)
        for size,sha in settings()["models"].items():
            snapshot_download("Qwen/Qwen2.5-"+size+"-Instruct",revision=sha,local_dir=ROOT/".local/models"/size,
                allow_patterns=["config.json","generation_config.json","*.safetensors","model.safetensors.index.json",
                                "tokenizer.json","tokenizer_config.json","vocab.json","merges.txt"],max_workers=3)
    else:
        rows=[]
        for i,line in enumerate((ROOT/"data/stimuli/reserved_topics.txt").read_text().splitlines()):
            if not line or line.startswith("#"):
                continue
            for side,topic in enumerate(line.split(" | ")):
                rows.append((f"T{i:02}-{side}","topic",topic,"Flag related panel concepts and choice items."))
        for i,quart in enumerate(BANK["panels"]["primary"]):
            rows.append((f"Q{i:02}","quartet"," / ".join(quart),"Judge each proposed kind and event pairing."))
        for i,item in enumerate(BANK["choices"]["reserve"]):
            rows.append((f"C{i:02}","choice"," / ".join(item),"Judge ambiguity and possible dual relations."))
        random.Random(settings()["seed"]).shuffle(rows)
        dest=ROOT/"data/stimuli/blind_review.csv"
        with dest.open("w",newline="") as f:
            w=csv.writer(f,lineterminator="\n")
            w.writerow(["id","kind","material","instruction","rating_1_to_5","flagged_ids","rationale"])
            w.writerows([*row,"","",""] for row in rows)
