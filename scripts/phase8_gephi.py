"""Native Gephi Toolkit import and fixed-coordinate signed preview, independent of Python graph parsing."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree as ET

os.environ.setdefault("SOURCE_DATE_EPOCH","1797292800")
root=Path(__file__).resolve().parents[1]
out=root/"results/ada_associations_v8/networks"
fig=root/"figures/phase8";cache=root/".local/phase8/gephi";classes=cache/"classes"
for folder in (fig,cache,classes):folder.mkdir(parents=True,exist_ok=True)
jar=Path(os.environ.get("GEPHI_TOOLKIT_JAR",root/".local/phase2/gephi-toolkit-0.10.1-all.jar"))
assert hashlib.sha256(jar.read_bytes()).hexdigest()=="3e4f5fd6c7d1d75c1e0bfbeae42cc58a1d22ae7c5d793a498e6c5842f22bf027"
def invoke(args):
    job=subprocess.run(list(map(str,args)),capture_output=True,text=True)
    if job.returncode:raise RuntimeError(job.stderr[-2100:]+job.stdout[-800:])
    return job.stdout.strip().splitlines()[-1] if job.stdout.strip() else ""
invoke(["java","-m","jdk.compiler/com.sun.tools.javac.Main","-proc:none","-cp",jar,"-d",classes,root/"scripts/Phase8Gephi.java"])
records={}
for phase in sys.argv[1:] or ["historical","fresh"]:
    for entry in json.loads((out/("index_"+phase+".json")).read_text()):
        name=entry["name"]
        if name in records:continue
        raw=cache/(name+".gexf");raw.write_bytes(gzip.decompress((out/(name+".gexf.gz")).read_bytes()))
        args=["java","-Xmx1g","-Djava.awt.headless=true","-Djava.util.prefs.userRoot="+str(cache/"prefs"),"-cp",os.pathsep.join((str(classes),str(jar))),"Phase8Gephi",raw]
        if entry["preview"]:args.append(fig/(name+"_gephi.svg"))
        text=invoke(args)
        if entry["preview"]:
            svg=ET.parse(args[-1])
            symbols=svg.find(".//*[@id='nodes']")
            assert symbols is not None and len(symbols)==entry["nodes"]
            invoke(["inkscape",args[-1],"--export-filename="+str(fig/(name+"_gephi.pdf"))])
        records[name]=dict(**entry,readback=text)
(out/"gephi_verification.json").write_text(json.dumps(records,indent=2)+"\n")
print("Native imports",len(records),"previews",sum(v["preview"] for v in records.values()))
