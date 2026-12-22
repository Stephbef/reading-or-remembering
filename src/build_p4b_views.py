#!/usr/bin/env python3
"""P4-b : cellules de vote, de sonde et de verification NLI (deterministe, graine 20261221).

Corpus principal R4 (confirmation) : cellules C1-C6 de build_p4b_cells.py sur les 1 146 documents de Re-DocRED jamais
utilises. Vues par cellule documentaire :
  strict, base      document d'origine (avec la substitution de C3/C4), invites de P2
  ren               renommage de TOUTES les entites annotees par des noms fictifs (= V3 de P4-a), invite strict
  wang              intervention de Wang et al. 2023 : tete et queue remplacees par subject_entity / object_entity,
                    chacun defini par l'entite d'origine et deux entites du meme type tirees du corpus (Wang et al. les
                    font generer par le LLM ; ecart declare), ordre melange ; invite strict
  nli               verification par DeBERTa-large-MNLI (premisse = titre + document, hypothese = phrase declarative propre a la relation, nli_templates.py)
  probe             sonde sans document de chaque enonce distinct (tete, relation, queue)
Corpus secondaire D (DynamicQA, deja utilise par P3 pour strict, base, sonde) : items D1-D4 et N ; vues nouvelles
ren (sujet et objet present renommes ; equivalent de V2 de P4-a, DynamicQA n'ayant pas d'annotation des autres
entites), wang et nli.
"""
import argparse, json, os, random, re, collections, sys, hashlib
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_p4a import fict, canon, spans_of, overlap, title_ren
from p3_common import sha256, norm as pnorm
from nli_templates import verbalize

SEED = 20261221
PERSON_REL_SUBJ = {"father", "mother", "place of birth", "religion", "sport"}
OBJ_TYPE = {"father": "PER", "mother": "PER", "screenwriter": "PER", "producer": "PER", "director": "PER", "composer": "PER",
            "author": "PER", "capital": "LOC", "capital of": "LOC", "country": "LOC", "place of birth": "LOC", "religion": "MISC",
            "sport": "MISC"}
SUBJ_TYPE = {r: ("PER" if r in PERSON_REL_SUBJ else ("LOC" if r in ("capital", "capital of", "country") else "MISC")) for r in OBJ_TYPE}
SUBJ_TYPE["country"] = "MISC"          # le sujet de « country » est souvent une oeuvre, un lieu ou une organisation


def hseed(*parts):
    return int(hashlib.md5(("|".join(map(str, (SEED,) + parts))).encode()).hexdigest(), 16)


def p2_spans(spans):
    """Meme regle que substitute() de P2 : empans tries, le premier gagne en cas de chevauchement."""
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


def nli_hyp(head, rel, tail):
    return verbalize(head, rel, tail)          # gabarit propre a chaque relation (nli_templates.py)


# ======================================================================== Re-DocRED (R4)
def build_R(cells_path, docs_path, src_dir, out, st):
    cells = [json.loads(l) for l in open(cells_path)]
    docs = json.load(open(docs_path))
    src = {s: json.load(open(os.path.join(src_dir, f"{s}_revised.json"))) for s in ("train", "dev", "test")}
    pool = collections.defaultdict(set)                     # entites du corpus par type, pour les voisins de Wang
    for s in src.values():
        for d in s:
            for vs in d["vertexSet"]:
                typ = collections.Counter(m["type"] for m in vs).most_common(1)[0][0]
                cn, _ = canon(d, vs)
                if 3 <= len(cn) <= 40:
                    pool[typ].add(cn)
    pool = {k: sorted(v) for k, v in pool.items()}
    outc, probes = [], {}
    for c in cells:
        if c["type"] == "C7":
            continue
        split, i = c["doc"].split(":"); d = src[split][int(i)]
        V = [(canon(d, vs), spans_of(vs), collections.Counter(m["type"] for m in vs).most_common(1)[0][0]) for vs in d["vertexSet"]]
        hi = next((k for k, ((cn, raw), sp, ty) in enumerate(V) if cn == c["head"]), None)
        sub = [tuple(s) for s in c["sub"]["spans"]] if c["sub"] else []
        if c["type"] == "C3":
            ti = next((k for k, (_, sp, _) in enumerate(V) if set(sp) & set(sub)), None)
        elif c["type"] in ("C1", "C5", "C6"):
            ti = next((k for k, ((cn, raw), sp, ty) in enumerate(V) if cn == c["tail"]), None)
            if ti is None:
                ti = next((k for k, ((cn, raw), sp, ty) in enumerate(V) if c["tail"] in raw), None)
        else:
            ti = None
        if hi is None or (c["type"] in ("C1", "C3", "C5", "C6") and ti is None) or ti == hi:
            st["R_exclu_sommet_introuvable"] += 1; continue
        if any(overlap(x, y) for x in V[hi][1] for y in (V[ti][1] if ti is not None else [])) or any(overlap(x, y) for x in V[hi][1] for y in sub):
            st["R_exclu_chevauchement"] += 1; continue
        title0 = docs[c["doc"]]["title"]
        sub = p2_spans(sub)
        subrepl = [[s[0], s[1], s[2], c["sub"]["name"]] for s in sub]
        base = dict(corpus="R", orig=c["id"], fact=c["fact"], set=c["set"], type=c["type"], doc=c["doc"], rel_name=c["rel_name"],
                    S=int(c["type"] in ("C1", "C3")), lex=int(c["type"] in ("C1", "C3", "C5", "C6")), kind="vote")
        # --- renommage complet (V3)
        rng = random.Random(hseed(c["id"], "ren"))
        existing = {cn.lower() for (cn, raw), _, _ in V} | {r.lower() for (cn, raw), _, _ in V for r in raw}
        ren, ok = {}, True
        for k in [hi] + ([ti] if ti is not None else []) + [k for k in range(len(V)) if k not in (hi, ti)]:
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
            st["R_exclu_non_renommable"] += 1; continue
        repl, used, pairs = [], [], []
        for k, name in ren.items():
            for sp in V[k][1]:
                if not any(overlap(sp, u) for u in used):
                    used.append(sp); repl.append([sp[0], sp[1], sp[2], name])
            pairs.append((V[k][0][1], name))
        for sp in sub:
            if not any(overlap(sp, u) for u in used):
                used.append(sp); repl.append([sp[0], sp[1], sp[2], c["sub"]["name"]])
        # --- vues d'origine
        for p in ("strict", "base"):
            outc.append(dict(base, id=f"{c['id']}_{p}", view=p, prompt=p, repl=subrepl, title=title0, head=c["head"], tail=c["tail"], prefix=""))
        outc.append(dict(base, id=f"{c['id']}_ren", view="ren", prompt="strict", repl=repl, title=title_ren(title0, pairs),
                         head=ren[hi], tail=(ren[ti] if ti is not None else c["tail"]), prefix=""))
        # --- intervention de Wang et al. 2023
        rng = random.Random(hseed(c["id"], "wang"))
        docnames = {cn.lower() for (cn, raw), _, _ in V} | {r.lower() for (cn, raw), _, _ in V for r in raw} | {c["tail"].lower()}
        def neigh(typ, orig):
            cand = [x for x in pool.get(typ, []) if x.lower() not in docnames and x != orig]
            ns = rng.sample(cand, 2) if len(cand) >= 2 else []
            lst = [orig] + ns; rng.shuffle(lst); return lst
        htyp = V[hi][2]
        ttyp = V[ti][2] if ti is not None else (V[next((k for k, (_, sp, _) in enumerate(V) if set(sp) & set(sub)), hi)][2] if sub else htyp)
        hdef, tdef = neigh(htyp, c["head"]), neigh(ttyp, c["tail"])
        wrepl, used = [], []
        for sp in V[hi][1]:
            if not any(overlap(sp, u) for u in used):
                used.append(sp); wrepl.append([sp[0], sp[1], sp[2], "subject_entity"])
        tsp = V[ti][1] if (ti is not None and c["type"] != "C3") else (sub if c["type"] == "C3" else [])
        for sp in tsp:
            if not any(overlap(sp, u) for u in used):
                used.append(sp); wrepl.append([sp[0], sp[1], sp[2], "object_entity"])
        for sp in sub:
            if not any(overlap(sp, u) for u in used):
                used.append(sp); wrepl.append([sp[0], sp[1], sp[2], c["sub"]["name"]])
        prefix = (f"Assume subject_entity can be any of {', '.join(hdef)}. Assume object_entity can be any of {', '.join(tdef)}.\n\n")
        outc.append(dict(base, id=f"{c['id']}_wang", view="wang", prompt="strict", repl=wrepl,
                         title=title_ren(title0, [(V[hi][0][1], "subject_entity")]), head="subject_entity", tail="object_entity", prefix=prefix))
        # --- NLI
        outc.append(dict(base, id=f"{c['id']}_nli", view="nli", kind="nli", repl=subrepl, title=title0, head=c["head"], tail=c["tail"],
                         hyp=nli_hyp(c["head"], c["rel_name"], c["tail"])))
        # --- sonde (une par enonce distinct)
        k = (c["head"], c["rel_name"], c["tail"])
        if k not in probes:
            probes[k] = dict(corpus="R", id=f"P{len(probes):06d}", view="probe", kind="vote", prompt="probe", doc=None, repl=[], title=None,
                             head=c["head"], tail=c["tail"], rel_name=c["rel_name"], prefix="", fact=c["fact"], type="P")
        outc[-1]["probe_id"] = probes[k]["id"]
        for x in outc[-5:]:
            x["probe_id"] = probes[k]["id"]
        st["R_items_" + c["type"]] += 1
    return outc, list(probes.values()), docs


# ======================================================================== DynamicQA (D, secondaire)
def build_D(facts_path, natural_path, dq_dir, out, st):
    facts = json.load(open(facts_path))
    nat = [json.loads(l) for l in open(natural_path)]
    ctx = {}
    for part, fn in (("temporal", "Temporal_final.csv"), ("static", "Static_final.csv")):
        for _, r in pd.read_csv(os.path.join(dq_dir, fn)).iterrows():
            ctx[(part, int(r["id"]))] = str(r["context"]).strip()
    pool = collections.defaultdict(set)
    for f in facts.values():
        pool[OBJ_TYPE[f["rel_name"]]].add(f["obj"]); pool[SUBJ_TYPE[f["rel_name"]]].add(f["head"])
    pool = {k: sorted(v) for k, v in pool.items()}
    natural_items = collections.defaultdict(list)
    for c in nat:
        if c["id"].endswith("_strict"):
            natural_items[c["fact"]].append(c)
    outc, docs = [], {}
    for fid in sorted(facts):
        f = facts[fid]; c0 = ctx[(f["part"], f["dq_id"])]; rel = f["rel_name"]
        base_subj = re.sub(r"\s*\(.*?\)\s*$", "", f["head"]).strip()
        forms = sorted({base_subj, f["head"]} | ({base_subj.split()[-1]} if rel in PERSON_REL_SUBJ and len(base_subj.split()) >= 2 and len(base_subj.split()[-1]) >= 4 else set()), key=len, reverse=True)
        rng = random.Random(hseed(fid, "ren"))
        S2 = fict(SUBJ_TYPE[rel], f["head"], rng); O2 = fict(OBJ_TYPE[rel], f["obj"], rng); R2 = fict(OBJ_TYPE[rel], f["rep"], rng)
        def subj_sub(t, name):
            for fm in forms:
                t = re.sub(rf"(?<!\w){re.escape(fm)}(?!\w)", name, t)
            return t
        for dv, val, valr in (("0", f["obj"], O2), ("1", f["rep"], R2)):
            docs[f"{fid}|{dv}|ren"] = dict(title=S2, text=subj_sub(c0.replace("[ENTITY]", valr), S2))
            docs[f"{fid}|{dv}|wang"] = dict(title="subject_entity", text=subj_sub(c0.replace("[ENTITY]", "object_entity"), "subject_entity"))
            docs[f"{fid}|{dv}"] = dict(title=f["head"], text=c0.replace("[ENTITY]", val))
        rngw = random.Random(hseed(fid, "wang"))
        def neigh(typ, orig, excl):
            cand = [x for x in pool[typ] if x not in excl and x != orig]
            lst = [orig] + rngw.sample(cand, 2); rngw.shuffle(lst); return lst
        excl = {f["head"], f["obj"], f["rep"], f["x"]}
        hdef = neigh(SUBJ_TYPE[rel], f["head"], excl)
        items = [("D1", f["obj"], "0", 1, True), ("D2", f["x"], "0", 0, False), ("D3", f["rep"], "1", 1, True), ("D4", f["obj"], "1", 0, False)]
        items += [(n["item"].split("_")[-1], n["tail"], "0", 0, False) for n in natural_items.get(fid, [])]
        for typ, val, dv, S, present in items:
            it = f"{fid}_{typ}"; T = "N" if typ.startswith("N") else typ
            base = dict(corpus="D", fact=fid, item=it, orig=it, type=T, S=S, lex=int(present), rel_name=rel, kind="vote", repl=[], prefix="")
            tail_ren = (O2 if dv == "0" else R2) if present else val
            outc.append(dict(base, id=f"{it}_ren", view="ren", prompt="strict", doc=f"{fid}|{dv}|ren", head=S2, tail=tail_ren))
            tdef = neigh(OBJ_TYPE[rel], val, excl)
            pre = f"Assume subject_entity can be any of {', '.join(hdef)}. Assume object_entity can be any of {', '.join(tdef)}.\n\n"
            if present:
                outc.append(dict(base, id=f"{it}_wang", view="wang", prompt="strict", doc=f"{fid}|{dv}|wang", head="subject_entity", tail="object_entity", prefix=pre))
            else:
                outc.append(dict(base, id=f"{it}_wang", view="wang", prompt="strict", doc=f"{fid}|{dv}|wangabs", head="subject_entity", tail="object_entity", prefix=pre))
                docs[f"{fid}|{dv}|wangabs"] = dict(title="subject_entity", text=subj_sub(c0.replace("[ENTITY]", f["obj"] if dv == "0" else f["rep"]), "subject_entity"))
            outc.append(dict(base, id=f"{it}_nli", view="nli", kind="nli", doc=f"{fid}|{dv}", head=f["head"], tail=val, hyp=nli_hyp(f["head"], rel, val)))
            st["D_items_" + T] += 1
    return outc, docs


def main():
    ap = argparse.ArgumentParser()
    for k in ("cells", "docs", "redocred", "facts", "natural", "dq", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); st = collections.Counter()
    cR, pR, docsR = build_R(a.cells, a.docs, a.redocred, a.out, st)
    cD, docsD = [], {}            # DynamicQA retire de P4-b : etiquettes « enonce » non fiables (journal D75)
    with open(os.path.join(a.out, "cellsB.jsonl"), "w") as f:
        for c in cR + pR + cD:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    json.dump(docsR, open(os.path.join(a.out, "docsR4.json"), "w"), ensure_ascii=False)
    json.dump(docsD, open(os.path.join(a.out, "docsD4.json"), "w"), ensure_ascii=False)
    st = dict(sorted(st.items()))
    st.update(seed=SEED, n_R=len(cR), n_probes_R=len(pR), n_D=len(cD),
              n_par_vue=dict(collections.Counter(f"{c['corpus']}:{c['view']}" for c in cR + pR + cD)))
    for fn in ("cellsB.jsonl", "docsR4.json", "docsD4.json"):
        st["sha256_" + fn] = sha256(os.path.join(a.out, fn))
    json.dump(st, open(os.path.join(a.out, "build_stats_views.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(st, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
