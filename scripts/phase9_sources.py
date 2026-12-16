"""Obtain publisher-deposited bibliography and a small vocabulary subset of published lexical norms."""
import csv
import hashlib
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from zipfile import ZipFile
root=Path(__file__).resolve().parents[1]
folder=root/"data/phase9"
prior=json.loads((root/"data/phase8/literature.json").read_text())["records"]
use={0,1,2,3,4,5,6,7,8,9,10,12,13,15,19,23,25,27}
added={
 "10.1515/9781400881970-018":"Shapley’s allocation averages marginal contributions over all factor orders. The crossed behavioral measurements use this established rule to split a checkpoint difference.",
 "10.1016/j.neuroimage.2014.12.078":"Cross-trial reliable-component filtering supplies the generalized eigenproblem for paired wordings.",
 "10.1038/s41586-019-1346-5":"Cross-validated PCA measures held-repeat signal variance along training directions.",
 "10.18653/v1/D19-1006":"Contextual word embeddings can have strong shared geometric directions. Here the measurements are behavioral response laws.",
 "10.1137/0707001":"Principal-angle perturbation bounds depend on an eigengap. Near ties motivate reporting subspaces.",
 "10.1214/009117905000000233":"A spiked Wishart phase transition depends on a sampling ensemble. Our sparse, heteroscedastic compositional data instead require a conditional reference.",
 "10.1145/1970392.1970395":"Sparse plus low-rank separation requires restrictions such as incoherence. Localized modes can violate them.",
 "10.1214/11-AOS949":"Latent-variable graphical models require identifiability conditions for sparse precision and low-rank components.",
 "10.1093/biostatistics/kxm045":"Penalized precision estimates describe conditional linear association under additional distributional assumptions.",
 "10.1143/JPSJ.12.570":"Equilibrium linear response has physical hypotheses. Our finite differences describe a controlled discrete stimulus.",
 "10.1016/j.neuroimage.2014.01.060":"Exchangeability blocks and whole-observation transformations motivate matched-set randomizations.",
 "10.3758/s13428-013-0403-5":"Published English concreteness ratings support loading interpretation with explicit word coverage.",
 "10.3758/BRM.41.4.977":"American subtitle frequency measures language exposure and complements written-corpus frequency.",
 "10.1177/17470218241239321":"Sequential human word-association responses exhibit priming. Each model cue here separately follows the prepared history.",
}
notes={r["doi"]:r["relevance"] for i,r in enumerate(prior) if i in use};notes.update(added)
def fetch(url):
    req=urllib.request.Request(url, headers={"User-Agent":"PersonaAssociations/1.0 scholarly metadata research"})
    with urllib.request.urlopen(req,timeout=45) as f:return f.read()
def citation(item):
    doi,note=item
    cache=root/".local/phase9/crossref"/(doi.replace("/","_")+".json")
    cache.parent.mkdir(parents=True,exist_ok=True)
    if not cache.exists():
        url="https://api.crossref.org/works/"+urllib.parse.quote(doi,safe="")
        for attempt in range(7):
            try:
                cache.write_bytes(fetch(url))
                break
            except urllib.error.HTTPError as error:
                if error.code not in (429,502,503,504) or attempt==6:raise
                time.sleep(min(32,2**attempt))
    d=json.loads(cache.read_bytes())["message"]
    assert d["DOI"].lower()==doi.lower()
    return dict(doi=d["DOI"],title=re.sub("<[^>]+>","",d["title"][0]),authors=[" ".join(v.get(k,"") for k in ("given","family")).strip() for v in d["author"]],
                year=d["published"]["date-parts"][0][0],venue=(d.get("container-title") or [""])[0],
                volume=d.get("volume",""),page=d.get("page",d.get("article-number","")),type=d["type"],publisher=d.get("publisher",""),url=d["URL"],relevance=note)
refs=[citation(item) for item in notes.items()]
(folder/"literature.json").write_text(json.dumps(dict(verified="2026-12-16",registry="Crossref publisher-deposited records",records=refs),ensure_ascii=False,indent=2)+"\n")
words=json.loads((root/"results/ada_associations_v6/instrument.json").read_text())["cues"]+json.loads((root/"configs/phase9.json").read_text())["alternative_vocabulary"]
# Exact redistribution of the study table identified by the original authors' Ghent resource.
url="https://raw.githubusercontent.com/ArtsEngine/concreteness/master/Concreteness_ratings_Brysbaert_et_al_BRM.txt"
raw=fetch(url)
reader=csv.DictReader(io.StringIO(raw.decode("utf-8-sig")),delimiter="\t")
lookup={row["Word"].lower():row for row in reader if row["Word"].lower() in words}
norms={w:dict(concreteness=float(lookup[w]["Conc.M"]),subtlex_count=int(lookup[w]["SUBTLEX"])) if w in lookup else None for w in words}
(folder/"lexical_norms.json").write_text(json.dumps(dict(source=url,source_sha256=hashlib.sha256(raw).hexdigest(),doi="10.3758/s13428-013-0403-5",words=norms),indent=2)+"\n")
print("Reference records",len(refs),"lexical coverage",len(lookup),"/",len(words))
