"""Independent word and topic geometry from a pinned local sentence encoder."""
from pathlib import Path
from zipfile import ZipFile
from transformers import AutoTokenizer, AutoModel
from persona_associations.device import gpu_tree
from phase6.text_features import REV
from .cohort import *

def run(args,device):
    folder=Path.home()/".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots"/REV
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    net=AutoModel.from_pretrained(folder,local_files_only=True,device_map={"":GPU}).eval()
    gpu_tree([*net.parameters(),*net.buffers()])
    def embed(texts):
        out=[]
        for start in range(0,len(texts),64):
            padded=tok(texts[start:start+64],padding=True,truncation=True,max_length=96,return_tensors="pt").to(GPU)
            h=net(**padded).last_hidden_state;mask=padded.attention_mask[:,:,None]
            out.append(unit(((h*mask).sum(1)/mask.sum(1)).double()))
        return torch.cat(out)
    vocabulary=WORDS+read(ROOT/"configs/phase9.json")["alternative_vocabulary"]
    word=embed(vocabulary); values={"word_embedding":word,"word_cosine":word@word.T}
    norms=read(DATA/"lexical_norms.json")["words"]
    values["concrete"]=tensor([norms[w]["concreteness"] for w in vocabulary])
    values["logfreq"]=tensor([norms[w]["subtlex_count"] for w in vocabulary]).log1p()
    with ZipFile(ROOT/".local/phase5/wordnet.zip") as z:
        lex={w:0 for w in vocabulary}
        for pos in ("noun","verb","adj","adv"):
            for line in z.read("wordnet/index."+pos).decode("ascii").splitlines():
                if line and not line[0].isspace():
                    items=line.split()
                    if items[0] in lex:lex[items[0]]+=int(items[2])
    values["senses"]=tensor([lex[w] for w in vocabulary]); indexes={}
    for phase,fs in training_rosters().items():
        topics=embed([word for f in fs for word in f["topics"]]).reshape(len(fs),2,-1)
        values["related_"+str(phase)]=(topics@word.T).amax(1)
        indexes[str(phase)]=[f["id"] for f in fs]
    checkpoint(OUT/"semantic.npz",**values)
    put(OUT/"semantic.json",dict(device=device,revision=REV,ids=indexes,wordnet_pos_count=lex,
        words=vocabulary,related_threshold=.35,norms_coverage=len(norms),
        definition="Topic relatedness is the maximum cosine to the two independent topic labels. No subject response enters the encoder. WordNet all-POS sense counts approximate lexical ambiguity."))
