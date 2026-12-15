"""Cache public human research norms for internal analysis, retaining immutable version receipts."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import argparse
import json

root=Path(__file__).resolve().parents[1]
cache=root/".local/phase7/human"
files={
    "eat.json":"https://raw.githubusercontent.com/dariusk/ea-thesaurus/36c4bb066ba270a2b207c1938b24be3b7348722b/ea-thesaurus.json",
    "swow_cues.csv":"https://raw.githubusercontent.com/SimonDeDeyne/SWOWEN-2018/ff25b867b95fb36597564534fdf306067f1f5ffb/output/2018/cueStats.SWOW-EN.R1.csv",
    "swow_responses.csv":"https://raw.githubusercontent.com/SimonDeDeyne/SWOWEN-2018/ff25b867b95fb36597564534fdf306067f1f5ffb/output/2018/responseStats.SWOW-EN.csv"}
parser=argparse.ArgumentParser()
parser.add_argument("--fetch",action="store_true")
args=parser.parse_args()
cache.mkdir(parents=True,exist_ok=True)
receipt=root/"data/phase7/external_sources.json"
pref=json.loads(receipt.read_text()) if receipt.exists() else {}
out={}
for name,url in files.items():
    path=cache/name
    if not path.exists():
        if not args.fetch:
            raise FileNotFoundError(f"Use --fetch to cache {name}")
        raw=urlopen(url,timeout=45).read()
        if name in pref:
            assert sha256(raw).hexdigest()==pref[name]["sha256"]
        tmp=path.with_suffix(".part")
        tmp.write_bytes(raw)
        tmp.replace(path)
    key=sha256(path.read_bytes()).hexdigest()
    out[name]=dict(url=url,sha256=key,size=path.stat().st_size,
        attribution=("Kiss, Armstrong, Milroy and Piper (1973), Edinburgh Associative Thesaurus. JSON transcription by Darius Kazemi (2015). Contains public sector information licensed under the Open Government Licence." if name=="eat.json" else "De Deyne, Navarro, Perfors, Brysbaert and Storms (2019). SWOW-EN18. Publicly authored R1 aggregate table, CC BY-NC-ND 3.0. Only calculated study-level comparisons are released."))
if pref:assert pref==out
else:receipt.write_text(json.dumps(out,indent=2)+"\n")
print([(x,v["size"]) for x,v in out.items()])
