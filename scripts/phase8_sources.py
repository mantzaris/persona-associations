"""Capture publisher-deposited bibliographic metadata for the focused Phase 8 review."""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parents[1]
# Relevance notes refer to primary research and distinguish the current statistical unit.
SOURCES={
"10.1038/nature09182": "Link communities and their word-association example place overlapping structure on edges. Their edge similarity and our repeated-history covariance define different networks.",
"10.1103/PhysRevE.80.016105": "Endpoint incidence defines a line graph. Our four-distinct-word validation removes that adjacency by design.",
"10.1038/s41593-020-00719-y": "Edge-centric functional connectivity treats edges as variables. Neural time samples and cross-wording conversation families have distinct generating processes.",
"10.1038/s41467-022-29775-7": "Analytical nulls show why edge-centric structure can reflect lower-order statistics. This motivates marginal and concentration controls.",
"10.1073/pnas.2005531117": "High-amplitude cofluctuations motivate sensitivity to a small number of high-energy observations.",
"10.1038/nn.4135": "Functional-connectome fingerprinting is an identification experiment. Our labels are families of controlled texts and candidates can have either orientation.",
"10.1126/science.1184819": "Multislice networks permit signed, multiplex and temporal organization. We compare subject and wording layers without assuming that they are interchangeable.",
"10.1103/PhysRevE.80.036115": "Signed community objectives distinguish positive and negative links. Spectral comparisons retain both signs and test held-out stability.",
"10.1109/TSP.2013.2238935": "Graph shifts define a signal calculus. Applying a shift is a predictive operation only after the graph, scale and variable space have been specified.",
"10.1038/nphys2741": "Network control and perturbation studies motivate separating a statistical mapping from a causal intervention on edges.",
"10.3758/s13428-018-1115-7": "Human free-association norms establish a behavioral network on words with a different elicitation and sampling unit.",
"10.1037/0033-295X.82.6.407": "Spreading activation motivates associative interpretation; this experiment observes output probabilities and does not track cognitive activation.",
"10.3758/BF03197629": "Human conceptual properties can depend on context. The present manipulation changes ordering while holding factual content fixed.",
"10.1038/s41597-025-05156-9": "LLM association norms provide a direct precedent for first-order elicitation with language models.",
"10.1177/17470218261487165": "A recent human–LLM word-association network comparison narrows claims of novelty to the controlled cross-wording edge-change experiment.",
"10.1111/rssb.12016": "Factor removal followed by thresholding motivates the sparse-plus-low-rank comparator. Its PSD consistency theorem does not transfer directly to an indefinite cross moment.",
"10.1214/08-AOS600": "Thresholded covariance estimation motivates held-out threshold selection under sparsity.",
"10.1111/j.1467-9868.2010.00740.x": "Resampled selection frequencies describe support stability. We do not invoke a false-positive guarantee for this different selector.",
"10.1198/016214504000000539": "Stepdown multiple testing motivates explicitly stating exchangeability and the family of individual claims.",
"10.1214/aos/1009210544": "Sample eigenvalues fluctuate in high dimensions. A visible sample eigenmode alone cannot establish a population module.",
"10.1016/S0022-0000(03)00025-4": "Discrete sparse projections provide norm-preserving comparison families against the Gaussian calculation.",
"10.1090/conm/026/737400": "The finite-set embedding result concerns distortion of distances. A binary angular decision is a weaker target.",
"10.1145/509907.509965": "Random-hyperplane hashing gives the one-dimensional angular sign probability.",
"10.1093/biomet/28.3-4.321": "Canonical correlations optimize paired linear projections and can overfit small paired samples.",
"10.1007/BF02289451": "The orthogonal Procrustes solution supplies an orientation-preserving-distance alignment comparator.",
"10.3389/neuro.06.004.2008": "Representational similarity compares pattern geometry rather than individual coordinates.",
"10.1126/science.3749885": "Population coding reconstructs direction from a population of tuned neurons. A behavioral association projection is not evidence of biological tuning.",
"10.1016/0047-259X(75)90042-1": "A reduced-rank least-squares model restricts the dimension of linearly predictable target variation.",
}
def fetch(pair):
    doi,note=pair
    url="https://api.crossref.org/works/"+urllib.parse.quote(doi,safe="/")
    req=urllib.request.Request(url,headers={"User-Agent":"PersonaAssociations/8 scholarly metadata research"})
    try:
        with urllib.request.urlopen(req,timeout=25) as file:v=json.load(file)["message"]
        return dict(doi=v["DOI"],title=v["title"][0],authors=[x.get("given","")+" "+x.get("family",x.get("name","")) for x in v.get("author",[])],
                    year=v.get("published",v["issued"])["date-parts"][0][0],venue=(v.get("container-title") or [""])[0],
                    url=v["URL"],relevance=note)
    except Exception as e:return dict(doi=doi,error=str(e))
if __name__=="__main__":
    dest=ROOT/"data/phase8/literature.json"
    cache={r['doi'].lower():r for r in json.loads(dest.read_text())['records']} if dest.exists() else {}
    rows=[]
    for doi,note in SOURCES.items():
        r=cache.get(doi.lower())
        if r is None:
            for attempt in range(3):
                r=fetch((doi,note))
                if 'error' not in r:break
                time.sleep(4+attempt*3)
            time.sleep(1.5)
        rows.append(r)
    failures=[r for r in rows if "error" in r]
    dest=ROOT/"data/phase8/literature.json"
    dest.write_text(json.dumps({"searched":"2026-12-15","queries":["LLM word association networks context order covariance edge changes across histories","edge time series edge functional connectivity lower-order null","line graph link community word associations","sparse covariance factor stability random matrices","random projection angular sign probability","canonical correlation representation alignment Procrustes","human free association context-dependent concepts"],"records":[r for r in rows if "error" not in r],"unresolved":failures},ensure_ascii=False,indent=2)+"\n")
    print("Retrieved",len(rows)-len(failures),"of",len(rows),"unresolved",failures)
