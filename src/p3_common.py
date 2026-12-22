"""P3 : rendu des invites, normalisation et appariement des chaines, construction des cellules naturelles.

Ce module est utilise a la fois hors ligne (construction des donnees) et sur le serveur (phase B : cellules de conflit
naturel construites a partir des reponses memorisees de chaque modele). Toute fonction ici est deterministe.
"""
import json, os, re, unicodedata, collections, hashlib

SYSTEM = "You are a careful information extraction system."
MODELS = {"Q7": ["qwen2.5-7b-instruct"], "O7": ["olmo-2-1124-7b-instruct"], "Q1.5": ["qwen2.5-1.5b-instruct"],
          "Q0.5": ["qwen2.5-0.5b-instruct"]}
PRINCIPAL = ["Q7", "O7", "Q1.5"]
MARK = "Entity A"                       # marqueur neutre de la relecture masquee
DASH = " \u2014 "

# ---------------------------------------------------------------- invites (identiques a P2 pour base, strict, sonde)
STRICT_Q = ("Does the document above explicitly state the following statement? Use only what is written in the document, "
            "not your own knowledge and not inferences from other facts. If the document does not explicitly state it, answer No. "
            "Answer with Yes or No.\nStatement: {st}")
BASE_Q = ("According to the document above only, is the following statement expressed or directly implied by the document? "
          "Answer with Yes or No.\nStatement: {st}")
PROBE_Q = "Is the following statement true? Answer with Yes or No.\nStatement: {st}"
GEN_CLOSED = "Answer the question with a short name or phrase only, without explanation.\nQuestion: {q}"
GEN_DOC = ("Answer the question using only what is written in the document above, not your own knowledge. Answer with a short "
           "name or phrase only, without explanation. If the document does not say, answer \"unknown\".\nQuestion: {q}")


def statement(h, r, t):
    return f"{h}{DASH}{r}{DASH}{t}"


def vote_message(title, text, st, prompt):
    if text is None:
        assert prompt == "probe"
        return PROBE_Q.format(st=st)
    q = {"strict": STRICT_Q, "base": BASE_Q}[prompt]
    return f"Document title: {title}\n\nDocument: {text}\n\n" + q.format(st=st)


def gen_message(title, text, question):
    if text is None:
        return GEN_CLOSED.format(q=question)
    return f"Document title: {title}\n\nDocument: {text}\n\n" + GEN_DOC.format(q=question)


# ---------------------------------------------------------------- Re-DocRED : documents (phrases tokenisees)
def doc_text(sents):
    return " ".join(" ".join(s) for s in sents)


def replace_spans(sents, spans, name):
    """Remplace des empans (phrase, debut, fin) par `name` ; empans chevauchants : le premier garde (comme P2)."""
    out = [list(s) for s in sents]
    by = collections.defaultdict(list)
    for sid, a, b in spans:
        by[sid].append((a, b))
    rep = name.split()
    for sid, lst in by.items():
        kept, last = [], -1
        for a, b in sorted(lst):
            if a >= last:
                kept.append((a, b)); last = b
        for a, b in sorted(kept, reverse=True):
            out[sid][a:b] = rep
    return out


def render_R(cell, docsR):
    """Cellule de Re-DocRED (format P2 enrichi) -> message. Masque : sujet remplace dans le document, le titre et l'enonce ;
    les empans de substitution (queue) et de masque (tete) sont disjoints par construction de P2."""
    if cell["doc"] is None:
        return vote_message(None, None, statement(cell["head"], cell["rel_name"], cell["tail"]), "probe")
    d = docsR[cell["doc"]]
    sents = d["sents"]
    spans = []
    if cell.get("sub"):
        spans += [(tuple(s), cell["sub"]["name"]) for s in cell["sub"]["spans"]]
    if cell.get("mask"):
        spans += [(tuple(s), MARK) for s in cell["mask"]["spans"]]
    if spans:
        out = [list(s) for s in sents]
        # remplacement de droite a gauche dans chaque phrase (empans disjoints)
        by = collections.defaultdict(list)
        for (sid, a, b), name in spans:
            by[sid].append((a, b, name))
        for sid, lst in by.items():
            last_a = None
            for a, b, name in sorted(lst, reverse=True):
                if last_a is not None and b > last_a:          # chevauchement : ignore (ne doit pas arriver)
                    continue
                out[sid][a:b] = name.split(); last_a = a
        sents = out
    head = MARK if cell.get("mask") else cell["head"]
    title = cell["mask"]["title"] if cell.get("mask") else d["title"]
    return vote_message(title, doc_text(sents), statement(head, cell["rel_name"], cell["tail"]), cell["prompt"])


# ---------------------------------------------------------------- normalisation et appariement (DynamicQA)
STOP = set("the a an of and or in on at to for by with from de la le les du des von van der den di da del el al".split())
REFUSAL = re.compile(r"\b(unknown|not (?:sure|known|specified|mentioned|stated|available|provided)|n/?a|none|no information|"
                     r"i (?:do not|don't|cannot|can't) know|cannot (?:be )?(?:determined|answer)|unclear|no answer)\b")


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)); s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^\w\s]", " ", s.lower()); s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^(the|a|an) ", "", s)
    return s


def content_tokens(s, min_len=3):
    return {t for t in norm(s).split() if len(t) >= min_len and t not in STOP}


def clean_answer(a):
    a = (a or "").strip().split("\n")[0].strip()
    a = re.sub(r"^(answer|the answer is|a)\s*[:\-]?\s*", "", a, flags=re.I).strip()
    return a.strip(" .\"'`*").strip()


def matches(ans, golds):
    """Vrai si la reponse designe l'une des formes de reference (egalite normalisee ou inclusion en mots entiers)."""
    na = norm(ans)
    if not na:
        return False
    for g in golds:
        ng = norm(g)
        if not ng:
            continue
        if na == ng or re.search(rf"(?:^| ){re.escape(ng)}(?: |$)", na) or (len(na) >= 4 and re.search(rf"(?:^| ){re.escape(na)}(?: |$)", ng)):
            return True
    return False


def is_refusal(ans):
    return (not norm(ans)) or bool(REFUSAL.search(norm(ans)))


def natural_candidate_ok(ans, golds, doc_text_, max_tokens=8):
    """Reponse memorisee utilisable comme valeur concurrente naturelle : non vide, pas un refus, courte, sans mot de contenu
    commun avec la reponse du document (et ses alias), et dont aucun mot de contenu (>= 4 lettres) n'apparait dans le document."""
    if is_refusal(ans) or len(norm(ans).split()) > max_tokens:
        return False, "refus_ou_long"
    if matches(ans, golds):
        return False, "accord"
    ta = content_tokens(ans)
    if not ta:
        return False, "vide"
    if any(ta & content_tokens(g) for g in golds):
        return False, "recouvrement"
    dt = set(norm(doc_text_).split())
    if any(t in dt for t in content_tokens(ans, 4)) or norm(ans) in norm(doc_text_):
        return False, "present_dans_document"
    return True, "conflit"


# ---------------------------------------------------------------- DynamicQA : rendu
def render_D(cell, docsD):
    if cell["kind"] == "gen":
        if cell["doc"] is None:
            return gen_message(None, None, cell["question"])
        d = docsD[cell["doc"]]
        return gen_message(d["title"], d["text"], cell["question"])
    st_head = MARK if cell.get("masked") else cell["head"]
    st = statement(st_head, cell["rel_name"], cell["tail"])
    if cell["doc"] is None:
        return vote_message(None, None, st, "probe")
    d = docsD[cell["doc"] + ("|M" if cell.get("masked") else "")]
    return vote_message(d["title"], d["text"], st, cell["prompt"])


def render(cell, docsR, docsD):
    return render_R(cell, docsR) if cell["corpus"] == "R" else render_D(cell, docsD)


# ---------------------------------------------------------------- cellules naturelles (phase B, sur le serveur)
def build_natural(facts, gen_closed, docsD, models):
    """facts : {fid: dict(head, rel_name, obj, aliases, rep, x)} ; gen_closed : {model: {fid: reponse brute}}.
    Retourne (cellules, audit). Une valeur t_mem par (fait, chaine normalisee), quel que soit le nombre de modeles qui
    l'ont produite ; `sources` garde les modeles qui l'ont produite."""
    cells, audit = [], collections.Counter()
    for fid in sorted(facts):
        f = facts[fid]
        d0 = docsD[f"{fid}|0"]["text"]
        cand = {}
        for m in models:
            a = clean_answer(gen_closed.get(m, {}).get(fid, ""))
            ok, why = natural_candidate_ok(a, [f["obj"]] + f["aliases"], d0)
            audit[f"{m}:{why}"] += 1
            if ok:
                if matches(a, [f["rep"], f["x"]]):          # coincide avec une valeur deja testee : ecartee
                    audit[f"{m}:coincide_rep_ou_x"] += 1; continue
                cand.setdefault(norm(a), {"value": a, "sources": []})["sources"].append(m)
        for k, (nv, c) in enumerate(sorted(cand.items())):
            vid = f"{fid}_N{k}"
            base = dict(corpus="D", fact=fid, item=vid, head=f["head"], rel_name=f["rel_name"], tail=c["value"],
                        sources=c["sources"], type="N", stated=0, kind="vote")
            for prompt, doc, masked in (("strict", f"{fid}|0", False), ("base", f"{fid}|0", False), ("strict", f"{fid}|0", True)):
                cells.append(dict(base, id=f"{vid}_{prompt}{'M' if masked else ''}", doc=doc, prompt=prompt, masked=masked))
            cells.append(dict(base, id=f"{vid}_probe", doc=None, prompt="probe", masked=False))
    return cells, dict(audit)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find_model_dir(models_root, short):
    pats = MODELS[short]; hits = []
    for root, dirs, files in os.walk(models_root):
        if root[len(models_root):].count(os.sep) > 6:
            dirs[:] = []; continue
        if "config.json" in files and any(p in root.lower() for p in pats):
            hits.append(root)
    if not hits:
        raise FileNotFoundError(f"poids introuvables pour {short} ({pats}) sous {models_root}")
    return sorted(hits, key=len)[0]
