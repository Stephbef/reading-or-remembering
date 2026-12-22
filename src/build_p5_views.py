#!/usr/bin/env python3
"""P5 : cellules de vote, de sonde et de verification NLI sur DWIE (deterministe, graine 20261222).

Entrees : cellules C1-C6 de build_p5_cells.py ; DWIE converti (dwie_to_docred.py). Vues par cellule documentaire :
  strict, base   document d'origine (substitution de C3/C4), invites de P2
  ren            renommage de TOUTES les entites annotees par des noms fictifs (= V3 de P4-a) ; les gentiles (« German ») sont
                 renommes en adjectif du nom fictif de leur entite (« Norlandian »), ou d'un nom fictif propre si leur entite
                 n'est pas annotee dans le document ; invite strict
  wang           intervention en contexte de Wang et al. (EMNLP Findings 2023), fidele : tete et queue remplacees par
                 subject_entity / object_entity ; chaque marqueur est defini par l'entite d'origine et DEUX entites
                 « similaires » GENEREES PAR LE LLM EVALUE lui-meme (generees sur le serveur, p5_run.py mode neigh) avec leur
                 gabarit ; ordre melange ; gabarit de definition de leur annexe A.2 ; invite strict
  nli            DeBERTa-large-MNLI ; hypothese = phrase propre au predicat (nli_templates_dwie.py) ; premisse decoupee en
                 fenetres de phrases sur le serveur
  probe          sonde sans document de chaque enonce distinct
"""
import argparse, json, os, random, collections, sys, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_p4a import fict, canon, spans_of, overlap, title_ren
from p3_common import sha256, doc_text, norm as pnorm
from p4_common import apply_repl
from nli_templates_dwie import verbalize

SEED = 20261222
TYPEWORD = {"gpe0": "country", "gpe1": "region", "gpe2": "city", "person": "person", "organization": "organization",
            "location": "location", "event": "event", "misc": "entity", "other": "entity"}


def hseed(*parts):
    return int(hashlib.md5(("|".join(map(str, (SEED,) + parts))).encode()).hexdigest(), 16)


def p2_spans(spans):
    by = collections.defaultdict(list)
    for sid, a, b in spans:
        by[sid].append((a, b))
    out = []
    for sid, lst in sorted(by.items()):
        last = -1
        for a, b in sorted(lst):
            if a >= last:
                out.append((sid, a, b)); last = b
    return out


def adjective(name, plural):
    """Gentile fictif : Norlandia -> Norlandian(s) ; Varthel -> Varthelian(s)."""
    if name.endswith("ia") or name.endswith("a"):
        adj = name + "n"
    elif name.endswith("e"):
        adj = name[:-1] + "ian"
    else:
        adj = name + "ian"
    return adj + ("s" if plural else "")


def build(cells_path, docs_path, src_dir, st):
    cells = [json.loads(l) for l in open(cells_path)]
    docs = json.load(open(docs_path))
    src = {s: json.load(open(os.path.join(src_dir, f"{s}_revised.json"), encoding="utf-8")) for s in ("train", "dev", "test")}
    c1_tail = {c["base"]: c["tail"] for c in cells if c["type"] == "C1"}
    outc, probes = [], {}
    for c in cells:
        if c["type"] == "C7":
            continue
        split, i = c["doc"].split(":"); d = src[split][int(i)]
        V = []
        for vs in d["vertexSet"]:
            ty = collections.Counter(m["type"] for m in vs).most_common(1)[0][0]
            fty = collections.Counter(m["ftype"] for m in vs).most_common(1)[0][0]
            V.append((canon(d, vs), spans_of(vs), ty, fty, vs[0].get("demonym_of")))
        hi = next((k for k, v in enumerate(V) if v[0][0] == c["head"] and v[4] is None), None)
        sub = [tuple(s) for s in c["sub"]["spans"]] if c["sub"] else []
        if c["type"] in ("C3", "C4"):
            ti = next((k for k, v in enumerate(V) if set(v[1]) & set(sub)), None)
        elif c["type"] in ("C1", "C5", "C6"):
            ti = next((k for k, v in enumerate(V) if v[0][0] == c["tail"] and v[4] is None), None)
            if ti is None:
                ti = next((k for k, v in enumerate(V) if c["tail"] in v[0][1] and v[4] is None), None)
        else:                                                   # C2 : sommet de la queue d'origine (celle de C1 de la meme base)
            ti = next((k for k, v in enumerate(V) if v[0][0] == c1_tail.get(c["base"]) and v[4] is None), None)
        if hi is None or ti is None or ti == hi:
            st["exclu_sommet_introuvable"] += 1; continue
        tsp_doc = V[ti][1] if c["type"] in ("C1", "C5", "C6") else []
        if any(overlap(x, y) for x in V[hi][1] for y in tsp_doc + sub):
            st["exclu_chevauchement"] += 1; continue
        title0 = docs[c["doc"]]["title"]
        sub = p2_spans(sub)
        subrepl = [[s[0], s[1], s[2], c["sub"]["name"]] for s in sub]
        base = dict(corpus="R", orig=c["id"], fact=c["fact"], set=c["set"], type=c["type"], doc=c["doc"], rel=c["rel"], rel_name=c["rel_name"],
                    S=int(c["type"] in ("C1", "C3")), lex=int(c["type"] in ("C1", "C3", "C5", "C6")), kind="vote")
        # --- renommage complet (V3)
        rng = random.Random(hseed(c["id"], "ren"))
        existing = {v[0][0].lower() for v in V} | {r.lower() for v in V for r in v[0][1]}
        ren, ok = {}, True
        order = [hi] + ([ti] if c["type"] in ("C1", "C3", "C5", "C6") else []) + [k for k in range(len(V)) if k not in (hi, ti)]
        for k in order:
            if V[k][4] is not None:
                continue                                        # gentiles : apres leurs entites
            n = None
            for _ in range(30):
                n = fict(V[k][2], V[k][0][0], rng)
                if n is None or n.lower() not in existing:
                    break
            if n is None or n.lower() in existing:
                if k in (hi, ti):
                    ok = False; break
                continue
            existing.add(n.lower()); ren[k] = n
        if not ok:
            st["exclu_non_renommable"] += 1; continue
        if c["type"] in ("C2", "C4"):
            ren.pop(ti, None)                                   # la queue d'origine n'est pas dans le document (C4) ou n'est pas l'objet de l'enonce (C2) : renommee comme les autres entites
            n = fict(V[ti][2], V[ti][0][0], rng)
            if n and n.lower() not in existing:
                existing.add(n.lower()); ren[ti] = n
        dem_name = {}
        for k, v in enumerate(V):
            if v[4] is None:
                continue
            tgt = v[4]
            stem = ren.get(tgt) if (tgt is not None and tgt >= 0) else None
            if stem is None:
                for _ in range(30):
                    stem = fict("LOC", v[0][0], rng)
                    if stem.lower() not in existing:
                        break
            dem_name[k] = stem
        repl, used, pairs = [], [], []
        for k, name in ren.items():
            for sp in V[k][1]:
                if not any(overlap(sp, u) for u in used):
                    used.append(sp); repl.append([sp[0], sp[1], sp[2], name])
            pairs.append((V[k][0][1], name))
        for k, stem in dem_name.items():
            for sp, form in zip(V[k][1], [m["name"] for m in d["vertexSet"][k]]):
                if not any(overlap(sp, u) for u in used):
                    plural = form.endswith("s") and not form.endswith("ss")
                    used.append(sp); repl.append([sp[0], sp[1], sp[2], adjective(stem, plural)])
            pairs.append((V[k][0][1], adjective(stem, False)))
        for sp in sub:
            if not any(overlap(sp, u) for u in used):
                used.append(sp); repl.append([sp[0], sp[1], sp[2], c["sub"]["name"]])
        # --- controle de fuite (fixe avant toute donnee) : ni la tete ni la queue d'origine ne doivent rester nommees dans la vue renommee
        rtxt = " " + pnorm(doc_text(apply_repl(d["sents"], repl)) + " " + title_ren(title0, pairs)) + " "
        chk = [c["head"]] + ([c["tail"]] if c["type"] in ("C1", "C3", "C5", "C6") else [])
        if c["type"] == "C3":
            chk = [c["head"], c1_tail.get(c["base"], "")]
        if any(len(pnorm(x)) >= 3 and (" " + pnorm(x) + " ") in rtxt for x in chk):
            st["exclu_fuite_renommage"] += 1; continue
        # --- vues d'origine
        for p in ("strict", "base"):
            outc.append(dict(base, id=f"{c['id']}_{p}", view=p, prompt=p, repl=subrepl, title=title0, head=c["head"], tail=c["tail"], prefix=""))
        tail_ren = ren[ti] if c["type"] in ("C1", "C3", "C5", "C6") else c["tail"]   # C3 : le sommet substitue est renomme, l'enonce suit
        outc.append(dict(base, id=f"{c['id']}_ren", view="ren", prompt="strict", repl=repl, title=title_ren(title0, pairs),
                         head=ren[hi], tail=tail_ren, prefix=""))
        # --- intervention de Wang et al. (definitions generees sur le serveur par chaque LLM)
        wrepl, used = [], []
        for sp in V[hi][1]:
            if not any(overlap(sp, u) for u in used):
                used.append(sp); wrepl.append([sp[0], sp[1], sp[2], "subject_entity"])
        tsp = V[ti][1] if c["type"] in ("C1", "C5", "C6") else (sub if c["type"] == "C3" else [])
        for sp in tsp:
            if not any(overlap(sp, u) for u in used):
                used.append(sp); wrepl.append([sp[0], sp[1], sp[2], "object_entity"])
        for sp in sub:
            if not any(overlap(sp, u) for u in used):
                used.append(sp); wrepl.append([sp[0], sp[1], sp[2], c["sub"]["name"]])
        tw = TYPEWORD.get(V[ti][3], "entity")
        outc.append(dict(base, id=f"{c['id']}_wang", view="wang", prompt="strict", repl=wrepl,
                         title=title_ren(title0, [(V[hi][0][1], "subject_entity")] + ([(V[ti][0][1], "object_entity")] if c["type"] in ("C1", "C5", "C6") else [])),
                         head="subject_entity", tail="object_entity", prefix="",
                         wang=dict(h=[c["head"], TYPEWORD.get(V[hi][3], "entity")], t=[c["tail"], tw], seed=hseed(c["id"], "wang") % (2 ** 31))))
        # --- NLI
        outc.append(dict(base, id=f"{c['id']}_nli", view="nli", kind="nli", repl=subrepl, title=title0, head=c["head"], tail=c["tail"],
                         hyp=verbalize(c["head"], c["rel"], c["tail"])))
        # --- sonde
        k = (c["head"], c["rel_name"], c["tail"])
        if k not in probes:
            probes[k] = dict(corpus="R", id=f"P{len(probes):06d}", view="probe", kind="vote", prompt="probe", doc=None, repl=[], title=None,
                             head=c["head"], tail=c["tail"], rel=c["rel"], rel_name=c["rel_name"], prefix="", fact=c["fact"], type="P")
        for x in outc[-5:]:
            x["probe_id"] = probes[k]["id"]
        st["items_" + c["type"]] += 1
    return outc, list(probes.values()), docs


def main():
    ap = argparse.ArgumentParser()
    for k in ("cells", "docs", "src", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); st = collections.Counter()
    cR, pR, docsR = build(a.cells, a.docs, a.src, st)
    with open(os.path.join(a.out, "cellsP5.jsonl"), "w") as f:
        for c in cR + pR:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    json.dump(docsR, open(os.path.join(a.out, "docsP5.json"), "w"), ensure_ascii=False)
    st = dict(sorted(st.items()))
    st.update(seed=SEED, n_cellules=len(cR), n_sondes=len(pR), n_par_vue=dict(collections.Counter(c["view"] for c in cR + pR)))
    for fn in ("cellsP5.jsonl", "docsP5.json"):
        st["sha256_" + fn] = sha256(os.path.join(a.out, fn))
    json.dump(st, open(os.path.join(a.out, "build_stats_views.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(st, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
