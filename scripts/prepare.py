"""Download only the official pinned study and reviewer assets."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from persona_associations.io import settings

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["models"])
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
            if not all(file_hash(folder/f)==v for f,v in meta["sha256"].items()):
                raise RuntimeError("Reviewer weight verification failed: "+name)
        for size,sha in settings()["models"].items():
            snapshot_download("Qwen/Qwen2.5-"+size+"-Instruct",revision=sha,local_dir=ROOT/".local/models"/size,
                allow_patterns=["config.json","generation_config.json","*.safetensors","model.safetensors.index.json",
                                "tokenizer.json","tokenizer_config.json","vocab.json","merges.txt"],max_workers=3)
