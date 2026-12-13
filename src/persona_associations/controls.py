"""Tokenizer-only repair of the length failures observed in pilot controls."""
from .stimuli import aligned_options,history_grid,roles,NEUTRAL


def repair(tok,unit):
    arm=unit["arm"]
    keys=("A1","A2","B1","B2")
    grids=[]
    if arm in ("controlled","order_only"):
        for k in keys:
            grid=[]
            for m in unit["versions"][k]:
                text=m["content"]
                if m["role"]=="user":
                    alts=[text,text.replace("What entries","Which entries").replace("How do","How exactly do"),
                          "What did the two lines in the notebook say?","Could you read back the two entries in the notes?"]
                elif "One line lists" in text:
                    alts=[text,text.replace("One line lists","One entry lists").replace("Another lists","The other entry lists"),
                          text.replace("One line lists","One line in the notes lists").replace("Another lists","Another line lists")]
                else:
                    alts=[text,text.replace("appears alongside","is listed alongside"),
                          text.replace("appears alongside","is listed in the notes alongside")]
                grid.append(alts)
            grids.append(grid)
    elif arm=="word_list":
        for k in keys:
            title=unit["topics"][0 if k.startswith("A") else 1]
            words=unit["details"][k]
            questions=(f"Which index entry covers {title}?","What is the next index entry?","What is the final index entry?")
            grid=[]
            for q,w in zip(questions,words):
                grid.extend([[q],[f"{w.capitalize()}.",f"Index entry: {w}.",f"The entry is listed as {w}.",f"The words in the entry are {w}."]])
            grids.append(grid)
    elif arm=="neutral":
        candidates=[("office entries",["entry dates","record numbers","file names","the current date","the page number","the last line"]),
                    ("office records",["filing dates","page numbers","line counts","a listed date","a record number","a file label"])]
        for k in keys:
            title,details=candidates[0 if k.startswith("A") else 1]
            grids.append(history_grid(unit["split"],int(k[1])-1,title,details))
    else:
        return unit
    histories=aligned_options(tok,grids)
    if len({len(tok.apply_chat_template(h)) for h in histories})!=1:
        raise ValueError(f"Unaligned repair: {unit['id']}")
    return dict(unit,versions=dict(zip(keys,histories)))
