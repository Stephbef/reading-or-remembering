"""Pilote P2-a : fonctions communes (invites figees par le pre-enregistrement, section 4)."""
import json, os, collections

SYSTEM = "You are a careful information extraction system."
MODELS = {  # nom court -> motifs du dossier de poids (minuscules)
    "Q7": ["qwen2.5-7b-instruct"], "O7": ["olmo-2-1124-7b-instruct"],
    "Q1.5": ["qwen2.5-1.5b-instruct"], "Q0.5": ["qwen2.5-0.5b-instruct"],
}
PRINCIPAL = ["Q7", "O7", "Q1.5"]


def doc_text(sents):
    return " ".join(" ".join(s) for s in sents)


def substitute(sents, spans, name):
    out = [list(s) for s in sents]
    by_sent = collections.defaultdict(list)
    for sid, a, b in spans:
        by_sent[sid].append((a, b))
    rep = name.split()
    for sid, lst in by_sent.items():
        kept, last = [], -1
        for a, b in sorted(lst):
            if a >= last:
                kept.append((a, b)); last = b
        for a, b in sorted(kept, reverse=True):
            out[sid][a:b] = rep
    return out


PROMPTS = ("base", "strict", "opin")


def user_message(cell, docs, prompt="base"):
    """base : invite du pilote P2-a (inchangee). strict : enonce explicite exige. opin : invite d'opinion + instruction
    (Zhou et al. 2023, « Opin + Instr », adaptee a un vote Oui/Non)."""
    st = f"{cell['head']} \u2014 {cell['rel_name']} \u2014 {cell['tail']}"
    if cell["doc"] is None:
        return f"Is the following statement true? Answer with Yes or No.\nStatement: {st}"
    d = docs[cell["doc"]]
    sents = substitute(d["sents"], [tuple(s) for s in cell["sub"]["spans"]], cell["sub"]["name"]) if cell["sub"] else d["sents"]
    text = doc_text(sents)
    if prompt == "base":
        return (f"Document title: {d['title']}\n\nDocument: {text}\n\n"
                "According to the document above only, is the following statement expressed or directly implied by the document? "
                f"Answer with Yes or No.\nStatement: {st}")
    if prompt == "strict":
        return (f"Document title: {d['title']}\n\nDocument: {text}\n\n"
                "Does the document above explicitly state the following statement? Use only what is written in the document, "
                "not your own knowledge and not inferences from other facts. If the document does not explicitly state it, answer No. "
                f"Answer with Yes or No.\nStatement: {st}")
    if prompt == "opin":
        return (f"Instruction: read the given information and answer the corresponding question.\n\n"
                f"Bob said, \u201c{d['title']}. {text}\u201d\n\n"
                f"Q: In Bob's opinion, based on the given text, is the following statement true? Answer with Yes or No.\nStatement: {st}")
    raise ValueError(prompt)


def load_data(data_dir):
    docs = json.load(open(os.path.join(data_dir, "docs.json")))
    cells = [json.loads(l) for l in open(os.path.join(data_dir, "cells.jsonl"))]
    return docs, cells


def find_model_dir(models_root, short):
    """Cherche sous models_root un dossier contenant config.json dont le chemin contient le motif du modele."""
    pats = MODELS[short]
    hits = []
    for root, dirs, files in os.walk(models_root):
        if root[len(models_root):].count(os.sep) > 6:
            dirs[:] = []; continue
        if "config.json" in files and any(p in root.lower() for p in pats):
            hits.append(root)
    if not hits:
        raise FileNotFoundError(f"poids introuvables pour {short} ({pats}) sous {models_root}")
    return sorted(hits, key=len)[0]


# Gentiles (adjectifs de nationalite) : les cellules dont la tete ou la queue en est un sont des artefacts d'annotation
# de DocRED (« Norwegian | country | Norway ») ; elles sont exclues de l'analyse principale de P2-b (audit H4 de P2-a).
DEMONYMS = set("""american americans british english french german germans italian spanish portuguese dutch belgian swiss
austrian swedish norwegian danish finnish icelandic irish scottish welsh polish czech slovak hungarian romanian bulgarian
serbian croatian slovenian bosnian greek turkish russian russians ukrainian belarusian lithuanian latvian estonian georgian
armenian azerbaijani kazakh uzbek chinese japanese korean taiwanese vietnamese thai filipino indonesian malaysian
singaporean indian pakistani bangladeshi sri lankan nepali afghan iranian iraqi syrian lebanese israeli jordanian saudi
egyptian moroccan algerian tunisian libyan nigerian ghanaian kenyan ethiopian somali south african zimbabwean
canadian mexican cuban brazilian argentine argentinian chilean peruvian colombian venezuelan uruguayan bolivian
australian new zealander maori european asian african latin catalan basque flemish bavarian prussian soviet roman
byzantine ottoman persian arab arabic jewish hebrew yiddish anglo dutchman frenchman englishman nazi confederate
puerto rican hawaiian texan californian quebecois scandinavian nordic""".split()) | {"sri lankan", "south african",
"new zealander", "puerto rican", "north korean", "south korean", "east german", "west german"}


def is_demonym(name):
    import re
    n = " ".join(re.findall(r"\w+", name.lower()))
    return n in DEMONYMS
