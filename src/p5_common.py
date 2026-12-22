"""P5 : rendu des cellules (votes, sondes, intervention de Wang et al., NLI par fenetres). Deterministe."""
import random, re
from p3_common import vote_message, statement, doc_text, norm
from p4_common import apply_repl

# Wang et al. (EMNLP Findings 2023), annexe A.2 : gabarit de generation des entites similaires et de definition des marqueurs
WANG_GEN = ('Name two {etype} entities similar to "{entity}". Separate the entities with ###, and do not add additional words '
            'before or after your answers. Provide random answers if you are not sure.')
WANG_DEF = "Assume that subject_entity is one of {subj}, while object_entity is one of {obj} in the following text.\n\n"


def wang_key(name, etype):
    return f"{name}|||{etype}"


def parse_neighbors(out, entity):
    """Deux entites au plus, distinctes, differentes de l'entite d'origine ; numerotation et guillemets retires."""
    res = []
    parts = out.split("###") if "###" in out else (out.split("\n") if "\n" in out.strip() else out.split(","))
    for part in parts:
        p = part.strip().split("\n")[0].strip()
        p = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", p).strip().strip('"“”\'').strip()
        if not p or len(p) > 60 or norm(p) == norm(entity) or any(norm(p) == norm(x) for x in res) or not norm(p):
            continue
        res.append(p)
        if len(res) == 2:
            break
    return res


def enum(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + (", and " if len(xs) > 2 else " and ") + xs[-1]


def wang_prefix(cell, neigh):
    w = cell["wang"]; rng = random.Random(w["seed"])
    sides = []
    for name, et in (w["h"], w["t"]):
        lst = [name] + list(neigh.get(wang_key(name, et), []))
        rng.shuffle(lst); sides.append(enum(lst))
    return WANG_DEF.format(subj=sides[0], obj=sides[1])


def doc_of(cell, docs):
    d = docs[cell["doc"]]
    return cell["title"], doc_text(apply_repl(d["sents"], cell["repl"]))


def render5(cell, docs, neigh=None):
    """Message utilisateur d'une cellule de vote ou de sonde."""
    st = statement(cell["head"], cell["rel_name"], cell["tail"])
    if cell["doc"] is None:
        return vote_message(None, None, st, "probe")
    title, text = doc_of(cell, docs)
    prefix = wang_prefix(cell, neigh or {}) if cell["view"] == "wang" else cell.get("prefix", "")
    return prefix + vote_message(title, text, st, cell["prompt"])


def nli_windows(cell, docs, tok, max_tokens=400):
    """Premisses de la verification NLI : titre + fenetres de phrases consecutives d'au plus max_tokens jetons (phrase trop
    longue : seule dans sa fenetre, tronquee a l'encodage). Fenetres sans chevauchement, ordre du document."""
    d = docs[cell["doc"]]
    sents = [" ".join(s) for s in apply_repl(d["sents"], cell["repl"])]
    title = cell["title"]
    lens = [len(tok.encode(s, add_special_tokens=False)) for s in sents]
    tl = len(tok.encode(title + ".", add_special_tokens=False))
    wins, cur, n = [], [], tl
    for s, l in zip(sents, lens):
        if cur and n + l > max_tokens:
            wins.append(cur); cur, n = [], tl
        cur.append(s); n += l
    if cur:
        wins.append(cur)
    return [f"{title}. " + " ".join(w) for w in wins] or [f"{title}."]
