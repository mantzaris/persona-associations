import csv
import gzip
import io
import json
from pathlib import Path
from persona_associations.io import ROOT, atomic_json, write_rows, read_rows, file_hash
OUT=ROOT/"results/ada_associations_v2"
OLD=ROOT/"results/ada_associations_v1"
FIG=ROOT/"figures/phase2"
NET=OUT/"networks"
LOCAL=ROOT/".local/phase2"
SEED=713209
GPU="cuda:0"
PASSES=("A1","A2","B1","B2")
def dump_gz(path,rows):
    rows=list(rows)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f, gzip.GzipFile(filename="",fileobj=f,mode="wb",mtime=0) as gz, io.TextIOWrapper(gz,encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
def json_at(p):
    return json.loads(Path(p).read_text())
