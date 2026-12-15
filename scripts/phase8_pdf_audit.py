"""Render every standalone plate and report page; save portable PDF verification receipts."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
from PIL import Image,ImageDraw,ImageFont,ImageChops

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/ada_associations_v8";FIG=ROOT/"figures/phase8";REP=ROOT/"report/phase8"
TMP=ROOT/".local/phase8/page_review";TMP.mkdir(parents=True,exist_ok=True)
MODE=sys.argv[1] if len(sys.argv)>1 else "release"
def read(cmd):
    return subprocess.check_output(list(map(str,cmd)),text=True,stderr=subprocess.STDOUT)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def doc(p):
    info=read(["pdfinfo",p]);count=int(re.search(r"^Pages:\s+(\d+)", info, re.M)[1])
    assert count>=1 and "Encrypted:       yes" not in info
    prefix=TMP/p.stem
    read(["pdftoppm","-r","112","-png",p,prefix])
    items=sorted(TMP.glob(p.stem+"-*.png"),key=lambda x:int(x.stem.rsplit("-",1)[1]))
    assert len(items)==count,(p.name,len(items),count)
    receipt=[]
    for n,img in enumerate(items,1):
        page=Image.open(img).convert("RGB");w,h=page.size
        bbox=ImageChops.difference(page,Image.new("RGB",page.size,"white")).convert("L").point(lambda v:255 if v>50 else 0).getbbox()
        assert bbox and bbox[2]-bbox[0]>.42*w and bbox[3]-bbox[1]>.22*h,(img.name,bbox)
        words=read(["pdftotext","-f",str(n),"-l",str(n),"-layout",p,"-"])
        assert "\ufffd" not in words,(p.name,n)
        if p.parent==REP:assert len(words.split())>=29,(p.name,n,len(words.split()))
        receipt.append(dict(page=n,width=w,height=h,ink_bbox=list(bbox),text_words=len(words.split()),raster_sha256=sha(img)))
    return dict(file_sha256=sha(p),pages=receipt),items

def sheets(label,paths,wide=False):
    cols=2;rows=2 if wide else 3;w=710 if wide else 450;h=450 if wide else 590
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",15)
    for start in range(0,len(paths),cols*rows):
        batch=paths[start:start+cols*rows]
        sheet=Image.new("RGB",(cols*w,rows*h),(221,227,229));draw=ImageDraw.Draw(sheet)
        for j,p in enumerate(batch):
            im=Image.open(p).convert("RGB");im.thumbnail((w-15,h-34))
            x=(j%cols)*w+(w-im.width)//2;y=(j//cols)*h+24
            sheet.paste(im,(x,y));draw.text(((j%cols)*w+8,(j//cols)*h+4),p.stem.replace("Phase_8_",""),fill=(25,51,59),font=font)
        sheet.save(TMP/(label+"_"+str(1+start//(cols*rows)).zfill(2)+".jpg"),quality=88)

figs=[];records={}
for p in sorted(FIG.glob("*.pdf")):
    svg=p.with_suffix(".svg");root=ET.parse(svg).getroot();assert root.tag.endswith("svg") and len(list(root.iter()))>20
    receipt,items=doc(p);assert len(items)==1
    records[str(p.relative_to(ROOT))]={**receipt,"svg_sha256":sha(svg)}
    figs+=items
sheets(MODE+"_figures",figs,True)
if MODE=="release":
    documents={}
    for p in sorted(REP.glob("Phase_8*.pdf")):
        receipt,items=doc(p);records[str(p.relative_to(ROOT))]=receipt
        documents[p.stem]=len(items);sheets(p.stem,items)
        log=ROOT/".local/phase8/latex"/p.stem/(p.stem+".log")
        lines=log.read_text(errors="replace").splitlines()
        bad=[v for v in lines if v.startswith("Overfull") and ("hbox" not in v or float(re.search(r"\(([\d.]+)pt",v)[1])>1)]
        assert not bad,(p.name,bad)
    assert len(documents)==2
    receipt=dict(renderer=read(["pdftoppm","-v"]).splitlines()[0],dpi=112,documents=documents,vector_pairs=len(figs),assets=records)
    (OUT/"pdf_verification.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(documents,len(figs),"PDF/SVG pairs")
else:
    print(len(figs),"rendered figures in",TMP)
