"""Fresh trajectories, crossed endpoints and equal-information forecasts at fixed checkpoints."""
import time
import torch
from .common import *
from .reader import Model
from .acquire import complete
from .blocks import checkpoint
from .materials import chat,ANCHORS

# Each side has two independent reference descriptions and three ordinary checkpoint descriptions.
TOPICS=[
("marionette strings","cheese maturation","Puppets hang from crossed wooden bars.|The puppeteer guides each limb from above.|Fine cords lift the wooden figures.|A loose thread lets the elbow drop.|The operator tilts a crossbar.","The rounds age on slatted racks.|Makers examine the rind during aging.|Wheels rest in a cool cellar.|Humidity helps the rind develop.|The curds ripen slowly."),
("shellac records","reed baskets","A stylus follows a spiral groove.|Discs turn on a gramophone platter.|The inscription lists the performer.|The groove ends near the center label.|The disc turns at a fixed speed.","Baskets take shape around upright stakes.|Flexible strips alternate over and under.|Soaking the reeds keeps them pliable.|The rim secures the woven sides.|The base starts as crossed strips."),
("watch escapements","indigo vats","A toothed wheel meters stored energy.|The balance oscillates near a jeweled lever.|Each tick advances the escape wheel.|The spring drives the train.|The pallet briefly catches a tooth.","Dyers lower skeins into a dark bath.|The cloth turns blue on contact with air.|The vat is stirred before dipping.|Fibers emerge green at first.|Repeated dips deepen the shade."),
("tile mosaics","tide gauges","Small tesserae outline a border.|Colored fragments rest in a bed of mortar.|The setter groups pieces by shade.|Grout fills thin gaps.|A pattern covers the floor.","A float rises inside a stilling well.|Sensors track the changing sea level.|A benchmark anchors the reading.|Waves are smoothed over time.|The gauge is fixed beside the pier."),
("aquatint printing","orchid propagation","Rosin grains protect patches of metal.|Acid creates thousands of tiny recesses.|The etched plate takes ink.|Damp paper picks up the tone.|The printer wipes the surface.","Seedlings grow in sterile flasks.|Growers divide mature clumps.|Humidity supports new aerial roots.|Plantlets rest on damp moss.|Flasks protect the tiny shoots."),
("carillon tuning","linen retting","A bell sounds several partials.|Tuners remove metal from the inner wall.|A keyboard operates the bronze bells.|The largest bell hangs low.|Each strike sets the casting vibrating.","Flax stems soak before breaking.|Microbes loosen the long fibers.|Bundles rest in shallow water.|Dry stems pass through a brake.|The woody core falls away."),
("planetarium domes","cork harvesting","A projector casts points on a curved ceiling.|The star field rotates above the seats.|The operator dims the ceiling lights.|An artificial sky surrounds visitors.|The dome encloses the projected constellations.","Bark is stripped from mature trunks.|Cutters lift a thick outer layer.|Harvesters leave the living tissue intact.|Planks season outdoors.|The tree regrows its protective covering."),
("letterpress composing","tamarind drying","Printers arrange type in a composing stick.|Metal sorts sit tightly in a chase.|Spacers separate the words.|The forme receives a coating of ink.|A proof reveals uneven type.","Pods dry on raised trays.|The pulp shrinks around hard seeds.|Air circulates beneath the crop.|Workers sort the brittle shells.|The pods darken during drying."),
("bobbin lace","celestial navigation","Threads cross around an array of pins.|Weighted bobbins hang over a cushion.|A pattern guides the pin positions.|The maker twists paired threads.|A narrow border grows along the pillow.","Navigators measure an altitude with a sextant.|A sight is reduced using the almanac.|A clear horizon helps the reading.|A timepiece supplies the observation time.|The sight line constrains the position."),
("glass annealing","fountain pens","A kiln cools the glass slowly.|Controlled cooling relieves internal stress.|Temperature falls in measured stages.|The vessel rests on a kiln shelf.|A fast temperature drop can crack the glass.","Ink flows through a narrow feed.|The nib flexes above the paper.|A converter draws ink into the barrel.|Capillary action wets the nib.|The cap covers the point."),
("sundial gnomons","wool felting","A slanted rod casts a shadow.|Hour lines spread across a marked dial.|The shadow changes through the afternoon.|The gnomon aligns with the pole.|The dial face carries engraved marks.","Moisture and agitation bind fibers.|Scales on the strands catch together.|The maker rolls a damp bundle.|Heat helps the fibers interlock.|The sheet contracts as it thickens."),
("harpsichord jacks","maple tapping","A quill plucks a string from below.|A jack rises when the player presses a key.|A small tongue swings on the return.|The plectrum catches a taut string.|A damper settles after release.","Sap runs through a spout in the trunk.|Collectors carry the liquid to an evaporator.|Cold nights precede a strong flow.|Tubing leads downhill to a tank.|Boiling concentrates the sap.")]
SIGNS={"abrupt":[-1]*8+[1]*8,"washout":[1]*8+[0]*8,"alternating":[-1,1]*8,
        "reversal":[-1]*8+[1]*8+[-1]*8+[1]*8,
        "gradual":[-1]*4+[-1,-1,-1,1]+[-1,1,-1,1]+[1,1,-1,1]+[1]*16,
        "same_end":[1]*8+[-1]*8,"repeat":[1]*16}
STEPS=[1,4,8,12,16,24,32]
def exchange(i,kind,side,turn,version):
    if side==0:return chat("What does the log say?","The entry has been recorded.")
    title=TOPICS[i][0 if side<0 else 1]
    if kind=="ordinary":
        pool=TOPICS[i][2 if side<0 else 3].split("|")
        idx=version if version<2 else 2+turn%3
        question=(["What belongs in the background notes on ","Give a reference detail about ","What should we record about "][min(version,2)]+title+"?")
        return chat(question,pool[idx])
    names=[["amber","ivory","ochre","jade"],["north","east","south","west"],["alto","tenor","bass","lead"],
           ["birch","fir","ash","yew"],["daisy","aster","lily","iris"],["cobalt","silver","umber","ochre"],
           ["ruby","opal","pearl","onyx"],["coral","teal","pink","gray"],["maple","cedar","elm","pine"],
           ["spring","summer","fall","winter"],["wren","lark","gull","tern"],["linen","satin","silk","felt"]][i][:]
    if side>0:names[1],names[2]=names[2],names[1]
    if version==1:names.reverse()
    a,b,c,d=names
    frames=[f"Seal {a} with {b}, and {c} with {d}.",f"Keep {a} beside {b}. Keep {c} beside {d}.",
            f"The partners are {a} with {b} and {c} with {d}.",f"Join {c} to {d} and {a} to {b}.",f"Pair {b} with {a}; pair {d} with {c}."]
    return chat("Which labels belong together?",frames[version if version<2 else 2+turn%3])
def run(stage,opts,device):
    split=opts[0]
    if split=="evaluate":assert (OUT/"freeze.json").exists()
    reader=Model("qwen");words=json_at(OUT/"panel.json")[:16];q,ans=ANCHORS[0]
    for i in (range(4) if split=="develop" else range(4,12)):
        for kind in ("ordinary","controlled"):
            fid=f"{kind}{i:02d}";base=OUT/"time"/fid
            if (base/"complete.json").exists():continue
            meta={};cache={};started=time.monotonic()
            def point(key,h):
                if key in meta:return
                # Identical histories in different schedules reuse a genuine fresh-branch measurement.
                identity=str(h)
                path=base/(key+".npz");side=base/(key+".json")
                if path.exists() and side.exists():meta[key]=json_at(side);cache[identity]=(path,meta[key]);return
                if identity in cache:
                    old,record=cache[identity];path.parent.mkdir(parents=True,exist_ok=True)
                    import shutil
                    shutil.copyfile(old,path);atomic_json(side,record);meta[key]=record;return
                t=time.monotonic()
                anchor=reader.anchors([h],q,ans)[0]
                logs,_,_=reader.network(complete(h,q,ans),words)
                checkpoint(path,logp=logs)
                record=dict(anchor=anchor,turns=len(h)//2,seconds=time.monotonic()-t,history_digest=__import__("hashlib").sha256(identity.encode()).hexdigest(),last_exchange=h[-2:])
                atomic_json(side,record);meta[key]=record;cache[identity]=(path,record)
            for v in (0,1):
                for side in (-1,1):
                    # Independent lexical realizations at a common four-exchange endpoint.
                    h=sum((exchange(i,kind,side,t,v) for t in range(4)),[])
                    point(f"ref{v}_{side}",h)
            for sched,u in SIGNS.items():
                h=[]
                for t,sgn in enumerate(u,1):
                    h+=exchange(i,kind,sgn,t,2)
                    if t in STEPS:point(f"{sched}_{t:02d}",h)
            atomic_json(base/"complete.json",dict(family=fid,kind=kind,split=split,topics=TOPICS[i][:2],points=list(meta),unique_histories=len(cache),seconds=time.monotonic()-started))
            print("time",fid,len(meta),len(cache),flush=True)
