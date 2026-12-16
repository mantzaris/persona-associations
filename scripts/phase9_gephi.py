"""Verify every new GEXF in the native Gephi graph model and render two fixed-layout previews."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET

root=Path(__file__).resolve().parents[1];folder=root/"results/ada_associations_v9/networks"
fig=root/"figures/phase9";cache=root/".local/phase9/gephi";classes=cache/"classes"
for d in (fig,cache,classes):d.mkdir(parents=True,exist_ok=True)
jar=root/".local/phase2/gephi-toolkit-0.10.1-all.jar"
assert hashlib.sha256(jar.read_bytes()).hexdigest()=="3e4f5fd6c7d1d75c1e0bfbeae42cc58a1d22ae7c5d793a498e6c5842f22bf027"
def run(cmd):
    p=subprocess.run(list(map(str,cmd)),capture_output=True,text=True)
    if p.returncode:raise RuntimeError(p.stderr[-1600:]+p.stdout[-900:])
    return p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
run(["java","-m","jdk.compiler/com.sun.tools.javac.Main","-proc:none","-cp",jar,"-d",classes,root/"scripts/Phase8Gephi.java"])
records=[]
for entry in json.loads((folder/"index.json").read_text()):
    name=entry["name"];g=cache/(name+".gexf");g.write_bytes(gzip.decompress((folder/(name+".gexf.gz")).read_bytes()))
    cmd=["java","-Xmx1g","-Djava.awt.headless=true","-Djava.util.prefs.userRoot="+str(cache/"prefs"),"-cp",os.pathsep.join(map(str,(classes,jar))),"Phase8Gephi",g]
    if entry["preview"]:cmd.append(fig/(name+"_gephi.svg"))
    receipt=run(cmd)
    if entry["preview"]:
        symbols=ET.parse(cmd[-1]).find(".//*[@id='nodes']");assert symbols is not None and len(symbols)==entry["nodes"]
        run(["inkscape",cmd[-1],"--export-filename="+str(fig/(name+"_gephi.pdf"))])
    records.append(dict(**entry,readback=receipt))
(folder/"native_verification.json").write_text(json.dumps(records,indent=2)+"\n")
print("Native Gephi imports",len(records))