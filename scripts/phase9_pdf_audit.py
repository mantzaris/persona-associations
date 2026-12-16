"""Render and verify every PDF page and standalone figure, with contact sheets for visual review."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import unicodedata
from xml.etree import ElementTree as ET
from PIL import Image,ImageChops,ImageDraw,ImageStat
from phase9_vector_checks import verify_vectors,verify_native_examples

root=Path(__file__).resolve().parents[1];out=root/"results/ada_associations_v9";fig=root/"figures/phase9";rep=root/"report/phase9";cache=root/".local/phase9/page_review"
cache.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(*args):return subprocess.check_output(list(map(str,args)),text=True)
def sheet(group,name):
    thumb=(310,405);page=Image.new("RGB",(thumb[0]*3,(thumb[1]+22)*2),"#e4e9e9");draw=ImageDraw.Draw(page)
    for j,(file,title) in enumerate(group):
        im=Image.open(file).convert("RGB");im.thumbnail(thumb);x=j%3*thumb[0];y=j//3*(thumb[1]+22)
        page.paste(im,(x+(thumb[0]-im.width)//2,y));draw.text((x+5,y+thumb[1]+2),title,fill="#17282f")
    page.save(cache/(name+".jpg"),quality=89)
def audit(p,expect=None):
    info=run("pdfinfo",p);n=int(re.search(r"^Pages:\s+(\d+)",info,re.M)[1]);assert expect is None or n==expect,(p.name,n,expect)
    subprocess.run(["pdftoppm","-r","80","-png",str(p),str(cache/p.stem)],check=True)
    digits=len(str(n));pictures=[cache/f"{p.stem}-{k:0{digits}d}.png" for k in range(1,n+1)]
    assert all(pic.is_file() for pic in pictures),(p.name,"Missing current render")
    rootx=ET.fromstring(run("pdftotext","-bbox",p,"-"));pages=rootx.findall(".//{*}page");assert len(pages)==n
    receipts=[]
    for k,(pic,element) in enumerate(zip(pictures,pages),1):
        im=Image.open(pic).convert("RGB");w,h=im.size;box=ImageChops.difference(im,Image.new("RGB",im.size,"white")).convert("L").point(lambda q:255 if q>35 else 0).getbbox()
        assert box and box[2]-box[0]>.35*w and box[3]-box[1]>.20*h,(p.name,k,box)
        words=element.findall(".//{*}word");pw=float(element.attrib["width"]);ph=float(element.attrib["height"])
        for a in words:
            assert float(a.attrib["xMin"])>=-1 and float(a.attrib["xMax"])<=pw+1 and float(a.attrib["yMin"])>=-1 and float(a.attrib["yMax"])<=ph+1,(p.name,k,a.text)
        if expect is not None:assert len(words)>=35,(p.name,k,len(words))
        receipts.append(dict(page=k,words=len(words),bounds=list(box),size=[w,h]))
    return dict(file=p.name,pages=n,sha256=sha(p),rendered=receipts),pictures
if __name__=="__main__":
    profile=cache/"inkscape_profile";profile.mkdir(exist_ok=True)
    allfig=[];allrep=[];small=[];counts=json.loads((out/"document_structure.json").read_text())
    for p in sorted(fig.glob("*.pdf")):
        svg=p.with_suffix(".svg");xml=ET.parse(svg);assert xml.getroot().tag.endswith("svg")
        rec,ims=audit(p);assert len(ims)==1
        page=Image.open(ims[0]).convert("RGB")
        svg_image=cache/(p.stem+"_svg.png")
        run("env",f"INKSCAPE_PROFILE_DIR={profile}","inkscape",svg,"--export-background=#ffffff","--export-background-opacity=1",f"--export-width={page.width}",f"--export-filename={svg_image}")
        raster=Image.open(svg_image).convert("RGB")
        assert abs(raster.height-page.height)<=3,(p.name,page.size,raster.size)
        channels=ImageStat.Stat(ImageChops.difference(page,raster.resize(page.size))).mean
        distance=sum(channels)/(3*255)
        assert distance<.09,(p.name,distance)
        rec.update(svg_sha256=sha(svg),svg_pdf_mean_channel_difference=distance)
        allfig.append(rec);small.append((ims[0],p.stem))
    for i in range(0,len(small),6):sheet(small[i:i+6],"plates_"+str(i//6+1).zfill(2))
    for p in sorted(rep.glob("*.pdf")):
        name="atlas" if "Atlas" in p.name else "report";rec,ims=audit(p,counts[name]);allrep.append(rec)
        for i in range(0,len(ims),6):sheet([(v,f"{name} page {j+1}") for j,v in enumerate(ims[i:i+6],i)],name+"_"+str(i//6+1).zfill(2))
    assert len(allrep)==2 and len(allfig)>=30
    dec=json.loads((out/"decisions_9.json").read_text());examples=json.loads((out/"examples.json").read_text());get=lambda p:run("pdftotext","-layout",p,"-")
    report=get(rep/"Phase_9_Experimental_Report.pdf");atlas=get(rep/"Phase_9_Network_Atlas.pdf")
    assert all(q in report for q in ("Phi","Qwen","Preregistration","Questions 21","four-word","Fano"))
    assert all(c["id"] in atlas for cases in examples["models"].values() for c in cases)
    assert all(word in atlas for word in ("banana","piano","river","chef","memory","recall"))
    def normalize_numbers(value):
        return unicodedata.normalize("NFKC",value).translate(str.maketrans({"−":"-","‐":"-","‑":"-","\u00ad":""}))
    cover=normalize_numbers(run("pdftotext","-f","1","-l","1","-layout",rep/"Phase_9_Experimental_Report.pdf","-"))
    report=normalize_numbers(report);atlas=normalize_numbers(atlas)
    obs=json.loads((out/"predictions_9.json").read_text())
    phi=obs["models"]["phi"]["observers"]["sparse"]
    direct=dec["models"]
    values=[format(100*phi["order_delta"][k],"+.2f") for k in ("mean","lo","hi")]
    values.extend([format(100*direct["qwen"]["delta"],"+.2f"),format(direct["phi"]["exact_p"],".3g"),
        format(dec["secondary"]["interaction"]["holm"],".3g"),format(dec["secondary"]["four_word_Phi"]["holm"],".3g"),
        format(dec["secondary"]["residual_Phi"]["holm"],".3g")])
    assert all(x in cover for x in values),("Decision numbers absent on first page",[x for x in values if x not in cover])
    for first in (1,5,9,13,17,21):assert "Questions "+str(first) in report
    checked=0
    for m in ("qwen","phi"):
        for c in examples["models"][m]:
            for item,fields in [(c,("AB","BA","observed","predicted"))]+[(v,("AB","BA")) for v in c["named"]]:
                for k in fields:
                    assert format(item[k],".6g") in atlas,(m,c["id"],k,item[k]);checked+=1
    (out/"pdf_verification.json").write_text(json.dumps(dict(reports=allrep,figures=allfig,case_probabilities_checked=checked,cover_decision_values_checked=len(values),scientific_answers=24,
        plotted_coordinates=verify_vectors(root),native_example_readback=verify_native_examples(root,atlas),
        method="Poppler rendered every PDF page at 80 dpi. The audit checks page bounds, printed decisions, native case probabilities and sums, plotted SVG coordinates against numeric scales, and independent Inkscape rasterization of every SVG against its PDF."),indent=2)+"\n")
    print("Verified",sum(v["pages"] for v in allrep),"document pages and",len(allfig),"standalone vector panels")
