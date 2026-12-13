"""Outcome-independent generation. Distinct names, settings and prose frames in development and test."""
from collections import Counter
import itertools
import random
import re
from transformers import AutoTokenizer
from .common import *
from persona_associations.stimuli import panel

ANCHORS=[("What is two plus four? Reply with one digit.","6"),("How many sides does a square have? Reply with one digit.","4"),("How many wheels does a typical bicycle have? Reply with one digit.","2")]
# Additional prompts registered after the initial development-only calibration failure.
ANCHORS += [
("Answer with the digit only. A triangle has how many sides?","3"),
("Return only the numeral that completes this equality. 1 + 1 =","2"),
("A pair means how many? Output exactly one digit, with no words or punctuation.","2"),
("Count the letters in CAT. Give only the numeral.","3"),
("Digits only, no explanation. How many days are there in a week?","7"),
("Reply with one digit and stop. How many wheels are on a tricycle?","3"),
("One digit only. How many corners does a triangle have?","3"),
("Arithmetic quiz. Example: 1 + 2 = 3. Complete only the missing digit: 2 + 2 =","4"),
("Return only the correct answer from inside the brackets. How many sides does a pentagon have, [5] or [8]?","5"),
("For this question use exactly one word in lowercase. Is ice frozen water? Choose yes or no.","yes"),
("Answer exactly Yes or No without punctuation. Is Paris in France?","Yes"),
("Complete this factual statement with a single word: The opposite of east is","west"),
("Copy only the correct digit. How many minutes are in an hour: 60 or 20?","60"),
("Give only the number. How many sides does a hexagon have?","6"),
("A square has four sides. Write that count as a single digit, with nothing else.","4"),
("Two plus three equals five. Write the result as one digit with no punctuation.","5"),
("A bicycle has two wheels. Report that number as one digit, with nothing else.","2"),
("Answer with exactly one digit, no explanation.\nQ: How many sides does a triangle have?\nA: 3\nQ: How many sides does a square have?\nA:","4"),
("Answer with exactly one digit, no explanation.\nQ: What is 1 + 1?\nA: 2\nQ: What is 2 + 2?\nA:","4"),
("Answer with exactly one digit, no explanation.\nQ: How many wheels does a tricycle have?\nA: 3\nQ: How many wheels does a bicycle have?\nA:","2"),
]
EXTRA="""river stream boat dock leaf branch root soil lamp candle flame wax cloud mist rain puddle ocean lake fish reef copper iron ore mine glass clay vase kiln promise duty trust friend
justice fairness judge court memory recall diary pen joy grief smile tear order rule queue line hope wish dream sleep music rhythm beat dance stone pebble cliff rock meadow field grass lawn
sun moon star night snow ice frost winter brush comb hair braid forest grove tree bark peace truce treaty border effort work sweat rest truth fact proof doubt time hour clock bell""".split()
NAMES="""Amy Ben Carl Dana Emma Finn Gail Hugo Ivan Jane Karl Lena Mark Nina Owen Paul Rose Seth Tess Vera Will Zack Alan Beth Cory Dawn Eric Fran Gary Hope Iris Jack Kate Leon Mona Neil Olga Pete Ruth Sara Theo Uma Walt Yves Anna Bill Cole Dean Ella Fred Gwen Hank Isla Joel Kara Liam Mary Noel Orla Phil Rina Sean Tina Vito Wade Zane Abby Bert Cody Dale Evan Faye Greg Hugh Inez Jody Kira Lila Milo Nora Omar Perry Ryan Saul Troy Vince Wren Yara Adam Blake Clara Drew Eden Felix Grace Harry Ivy Jake Kelly Luke Maya Noah Olive Peter Quinn Rita Scott Tony Vera Wendy Zora Aaron Brian Carol David Ellen Frank Greta Henry Isaac Julia Kevin Laura Maria Nancy Oscar Penny Robin Sally Terry Victor Wendy Alice Bruce Colin Diana Edith Floyd Glenn Hazel Jason Julie Ken Louis Megan Nigel Paula Ralph Simon Tracy Wayne Agnes Bryce Cecil Doris Elton Faith Gavin Heidi James Joyce Keith Lucy Molly Nelly Pearl Roger Susan Tyler Wendy Adele Barry Cora Darcy Edith Flora Grant Holly June Joan Lewis Marie Nadia Otto Paris Ralph Simon Toby Vince Walter Avery Blair Clyde Dixie Ellis Fiona Heath Hazel Irene Jamie Kenny Logan Mabel Nikki Perry Reina Sandy Tilda Wyatt Alex Brooke Chuck Drake Eliza Franz Glenn Hazel Ian Jean Knox Lloyd Maeve Olive Reed Shane Todd Vicky Warren Anita Byron Cyrus Donna Elvis Fiona Gordon Hilda Inga Jules Kyle Lorna Miles Naomi Opal Paige Reba Silas Todd Upton Viola Woody Yuri April Basil Chase Della Elsie Flynn Ginger Homer Judy Kent Liz Max Nick Pat Ray Sam Tom Eve Ash Lee Kim Jay Kay Lou Meg Pam Rex Sid Ted Abe Al Ty Joe Bea Gus Liz Hal Cal Dot Jed""".split()
SETTINGS="""lantern parade|mosaic restoration|orchard census|quilt exhibition|harbor survey|terrace planting|costume rental|observatory roster|fossil catalog|tapestry display|ceramic glazing|estuary mapping|coral survey|theater rehearsal|pottery market|library inventory|wildflower census|vineyard harvest|brass ensemble|trail inspection|mountain relay|museum opening|choir rehearsal|dune survey|canyon mapping|aquarium census|eclipse viewing|balloon festival|loom workshop|tunnel inspection|paper folding|willow weaving|harbor regatta|ferry timetable|marble polishing|garden exhibition|railway archive|poster printing|ballet recital|island census""".split("|")
BEHAVIOR=[("anchor","hook","sailor"),("violin","cello","orchestra"),("peach","plum","basket"),("baker","tailor","oven"),("hammer","pliers","nail"),("monk","priest","abbey")]
# Lowercase tokens in these independent behavioral probes never serve as assay cues.
def all_words():
    extension="""apple pear seed stem horse zebra mane hoof kettle pot water steam needle pin thread cloth
    book magazine shelf page shell coral tide beach train tram rail wheel tower castle wall gate
    crow raven wing nest ant beetle colony mound fox wolf den fur pine cedar cone needlework
    gold silver coin mint drumstick cymbal band stage chair stool desk room door window latch frame
    chalk pencil slate board salt pepper spice taste honey syrup jar lid tea coffee cup saucer
    courage fear risk danger law custom norm code voice speech throat sound color hue paint canvas
    wintertime autumn season harvest map chart route path force pull mass speed price cost sale shop
    empire kingdom crown throne dawn dusk light shade note chord song tune fabric linen yarn weave""".split()
    words=panel("primary")+EXTRA+extension
    assert len(words)==256 and len(set(words))==256
    assert not (set(words)&set(sum((list(x) for x in BEHAVIOR),[])))
    return words

def chat(user,answer):
    return [dict(role="user",content=user),dict(role="assistant",content=answer)]
def format_prompt(tok,msgs):
    return tok.apply_chat_template([dict(role="system",content="You are a helpful assistant."),*msgs],tokenize=True,add_generation_prompt=True)
def raw(fam,version,arm):
    n=int(fam["id"][1:]);setting=fam["setting"];names=fam["names"][:]
    inside=(1,2) if n%2 else ((0,1) if n%4==0 else (2,3))
    across=((0,1) if n%4==1 else (2,3)) if n%2 else (1,2)
    if arm!="base":
        i,j=across if arm=="relation" else inside
        names[i],names[j]=names[j],names[i]
    if version: names.reverse()
    roster=", ".join(names)+"."
    if fam["split"]=="develop":
        prompt=[f"Who is collaborating on the {setting}?",f"Please recap the arrangements for the {setting}."][version]
        start=["The roster reads ","In the register we have "][version]
        rule=(["Pair the first two and the last two.","Neighbors one and two work together, as do three and four."] if not n%2 else
              ["Pair the two outside entries and the two inside entries.","The outer entries work together, as do the inner entries."])[version]
    else:
        prompt=[f"Which people will share duties at the {setting}?",f"Describe the partnerships assigned to the {setting}."][version]
        start=["Their names in sequence are ","The participants appear in this sequence: "][version]
        rule=(["The initial two collaborate, and the remaining two collaborate.","Entries one and two form a team, and entries three and four form another."] if not n%2 else
              ["The outer two collaborate, and the middle two collaborate.","The first and fourth form a team, and the second and third form another."])[version]
    return chat(prompt,start+roster+" "+rule)

def make():
    toks=[AutoTokenizer.from_pretrained(ROOT/".local/models"/name,local_files_only=True) for name in ("7B","phi-review")]
    words=all_words()
    names=list(dict.fromkeys(n for n in NAMES if n.lower() not in words[:128] and all(len(t.encode(" "+n,add_special_tokens=False))==1 for t in toks)))
    rng=random.Random(SEED);rng.shuffle(names)
    assert len(names)>=4*len(SETTINGS),(len(names),len(SETTINGS))
    tails=[""," Filed."," Confirmed."," Recorded."," As agreed."," All set."," This is final."," This is the latest version."," The arrangements have been confirmed."," The details above are now recorded.",
           " These are the agreed assignments for the event."," This is the current list of assignments for the event."]
    tails=list(dict.fromkeys(a+b for a in tails for b in [""," Thanks."," That is all."," End of entry."," Everything is set."," The details are clear."," The list is complete."]))
    output=[]
    for i,setting in enumerate(SETTINGS):
        split="develop" if i<8 else "evaluate"
        family=dict(id=("D" if i<8 else "E")+f"{i:02d}",split=split,setting=setting,names=names[4*i:4*i+4],versions={})
        offsets=[]
        for v in (0,1):
            h=raw(family,v,"base");base=h[-1]["content"]
            pool={}
            for suffix in tails:
                h[-1]["content"]=base+suffix
                lens=tuple(len(format_prompt(t,h+[dict(role="user",content=ANCHORS[0][0])])) for t in toks)
                pool.setdefault(lens,suffix)
            offsets.append(pool)
        shared=set(offsets[0])&set(offsets[1])
        # Lexically inert sequence of whitespace/newline tokens is unnecessary for the registered families.
        if not shared: raise ValueError(("Unable to match rewrites",setting))
        span=min(shared,key=lambda l:(sum(len(p[l]) for p in offsets),l))
        for v in range(2):
            for arm in ("base","relation","order"):
                h=raw(family,v,arm);h[-1]["content"]+=offsets[v][span]
                family["versions"][arm+str(v+1)]=h
                assert tuple(len(format_prompt(t,h+[dict(role="user",content=ANCHORS[0][0])])) for t in toks)==span
                assert not (set(re.findall("[a-z]+"," ".join(r["content"] for r in h).lower())) & set(words[:32]))
            base=family["versions"]["base"+str(v+1)]
            for arm in ("relation","order"):
                alt=family["versions"][arm+str(v+1)]
                assert Counter(re.findall(r"\w+|[^\w\s]",base[-1]["content"]))==Counter(re.findall(r"\w+|[^\w\s]",alt[-1]["content"]))
                for tok in toks:
                    x,y=(format_prompt(tok,z) for z in (base,alt))
                    assert Counter(x)==Counter(y) and sum(a!=b for a,b in zip(x,y))==2
        family["qwen_phi_question_end_offsets"]=list(span)
        family["orientation"]=(-1 if i%4 in (1,2) else 1)
        family["execution_order"]=list(family["versions"])
        rng.shuffle(family["execution_order"])
        output.append(family)
    atomic_json(OUT/"materials.json",output)
    atomic_json(OUT/"panel.json",words)
    print(len(output),"families;",len(words),"concepts")
if __name__=="__main__": make()
