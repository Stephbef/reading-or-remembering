#!/usr/bin/env python3
"""P5 : construction des cellules C1-C7 sur DWIE converti au format Re-DocRED (dwie_to_docred.py) ; derive de build_p4b_cells.py.
Differences avec P4-b : (1) type d'entite = type fin de DWIE (ftype : gpe0, gpe2, person, organization...) ; (2) les liens Wikipedia
servent aussi de cle de regroupement des faits entre documents ; (3) les gentiles (« German » pour Germany) comptent comme des
formes de l'entite pour TOUS les controles d'absence (une cellule « queue absente » ne doit pas contenir « German » si la queue est
Germany) ; (4) les sommets gentiles ne sont jamais tete, queue ni entite co-presente C5 ; (5) aucun document exclu (corpus neuf) ;
(6) pas de plafond sur U.

Ancien en-tete : Construction du jeu de cellules du pilote P2-a (pre-enregistrement du 18/12/2026, sections 2 et 4).

Entree : Re-DocRED (train/dev/test revises, commit ccfb54f5) et rel_info.json (libelles Wikidata des 96 relations).
Sortie : docs.json (documents utilises), cells.jsonl (une ligne par cellule), build_stats.json.
Deterministe : graine 20261218. Ce fichier est execute chez Claude ; le serveur ne recoit que ses sorties.
"""
import json, os, re, sys, random, collections, hashlib

SEED = 20261222
N_R, DOCS_PER_R, N_U, N_C6 = 10**9, 3, 10**9, 10**9


def norm(s):
    """Minuscules et suite de mots alphanumeriques : « Saint-Étienne » et « Saint - Étienne » coincident."""
    return " ".join(re.findall(r"\w+", s.lower()))


def doc_text(sents):
    return " ".join(" ".join(s) for s in sents)


def substitute(sents, spans, name):
    """Remplace chaque mention (sent_id, debut, fin) par les jetons de `name`. Mentions imbriquees : la premiere gagne."""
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


def has_name(text_norm, names):
    """Vrai si un des noms apparait comme suite de mots entiers dans le texte normalise."""
    padded = " " + text_norm + " "
    return any((" " + n + " ") in padded for n in names)


def main(src_dir, rel_info_path, out_dir, p2_dir="-"):
    rng = random.Random(SEED)
    EXCL_DOCS, EXCL_FACTS = set(), set()                  # corpus neuf : aucune exclusion
    rel_info = json.load(open(rel_info_path))
    ALIAS = {k: set(v) for k, v in json.load(open(os.path.join(src_dir, "aliases.json"), encoding="utf-8")).items()}
    docs = []
    for split in ["train", "dev", "test"]:
        for i, d in enumerate(json.load(open(os.path.join(src_dir, f"{split}_revised.json"), encoding="utf-8"))):
            d["key"] = f"{split}:{i}"; docs.append(d)
    ND = len(docs)

    # --- entites
    E = []
    for d in docs:
        ents = []
        for vs in d["vertexSet"]:
            typ = collections.Counter(m["ftype"] for m in vs).most_common(1)[0][0]
            raw = [" ".join(d["sents"][m["sent_id"]][m["pos"][0]:m["pos"][1]]) for m in vs]   # forme de surface du document
            names = {norm(n) for n in raw if len(norm(n)) >= 3}
            canon = max(raw, key=len) if raw else ""
            link = {n for n in names if (typ != "person" or len(n.split()) >= 2)}   # personnes : au moins deux mots
            wiki = vs[0].get("link")
            if wiki:
                link.add("wiki:" + wiki)
            spans = [(m["sent_id"], m["pos"][0], m["pos"][1]) for m in vs]
            dem = vs[0].get("demonym_of") is not None
            ents.append(dict(type=typ, names=names, link=link, canon=canon, spans=spans, demonym=dem, alias=set(ALIAS.get(wiki, set())) if wiki else set()))
        for k, vs in enumerate(d["vertexSet"]):            # gentiles de ce document rattaches a leur entite
            tgt = vs[0].get("demonym_of")
            if tgt is not None and tgt >= 0:
                ents[tgt]["alias"] |= ents[k]["names"]
        E.append(ents)
    TXT = [norm(doc_text(d["sents"])) for d in docs]
    TITLE = [norm(d["title"]) for d in docs]

    # --- faits et regroupement entre documents
    facts = []
    for di, d in enumerate(docs):
        seen = set()
        for l in d.get("labels", []):
            k = (l["h"], l["r"], l["t"])
            if k not in seen and l["h"] != l["t"]:
                seen.add(k); facts.append((di, l["h"], l["r"], l["t"]))
    parent = list(range(len(facts)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    keymap = {}
    for fi, (di, h, r, t) in enumerate(facts):
        eh, et = E[di][h], E[di][t]
        for a in sorted(eh["link"]):
            for b in sorted(et["link"]):
                k = (r, eh["type"], a, et["type"], b)
                if k in keymap:
                    parent[find(fi)] = find(keymap[k])
                else:
                    keymap[k] = fi
    clusters = collections.defaultdict(list)
    for fi in range(len(facts)):
        clusters[find(fi)].append(fi)
    def cl_excluded(fis):
        for f in fis:
            di, h, r, t = facts[f]
            for a in E[di][h]["names"]:
                for b in E[di][t]["names"]:
                    if (r, a, b) in EXCL_FACTS:
                        return True
        return False
    EXCL_CL = {c for c, fis in clusters.items() if cl_excluded(fis)}
    labels_by_doc = [set() for _ in docs]
    for (di, h, r, t) in facts:
        labels_by_doc[di].add((h, r, t))

    def annotated_anywhere(r, eh, et):
        return any((r, eh["type"], a, et["type"], b) in keymap for a in eh["link"] for b in et["link"])

    # --- queues candidates par (relation, type)
    tails = collections.defaultdict(list)
    for (di, h, r, t) in facts:
        tails[(r, E[di][t]["type"])].append((di, t))

    def forms(e):
        return e["names"] | e["alias"]

    def spans_overlap(s1, s2):
        return any(a[0] == b[0] and a[1] < b[2] and b[1] < a[2] for a in s1 for b in s2)

    def base_ok(fi):
        di, h, r, t = facts[fi]
        eh, et = E[di][h], E[di][t]
        if not et["names"] or not eh["names"]:
            return False
        if spans_overlap(eh["spans"], et["spans"]):
            return False
        if eh["demonym"] or et["demonym"]:
            return False
        if has_name(TITLE[di], forms(et)):              # la queue (ou son gentile) figure dans le titre : substitution impossible
            return False
        sub = norm(doc_text(substitute(docs[di]["sents"], et["spans"], "@@SUB@@")))
        if has_name(sub, forms(et)):                    # la queue reste citee ailleurs, sous son nom ou son gentile
            return False
        return True

    def pick_tstar(fis):
        di0, h0, r, t0 = facts[fis[0]]
        typ = E[di0][t0]["type"]
        cand = tails[(r, typ)]
        tnames = set().union(*[forms(E[facts[f][0]][facts[f][3]]) for f in fis])
        hnames = set().union(*[forms(E[facts[f][0]][facts[f][1]]) for f in fis])
        for _ in range(60):
            dj, tj = cand[rng.randrange(len(cand))]
            es = E[dj][tj]
            if not es["names"] or es["demonym"] or forms(es) & tnames or forms(es) & hnames:
                continue
            if len(norm(es["canon"])) < 3:
                continue
            cn = norm(es["canon"])                       # ni l'un contenu dans l'autre (« York » / « New York »)
            if has_name(cn, tnames) or any(has_name(n, es["names"]) for n in tnames):
                continue
            ok = True
            for f in fis:
                di, h, _, _ = facts[f]
                if has_name(TXT[di], forms(es)) or has_name(TITLE[di], forms(es)) or annotated_anywhere(r, E[di][h], es):
                    ok = False; break
            if ok:
                return es["canon"], sorted(forms(es))
        return None

    def pick_tprime(fi):
        di, h, r, t = facts[fi]
        typ = E[di][t]["type"]
        opts = [j for j, e in enumerate(E[di]) if j not in (h, t) and e["type"] == typ and e["names"] and not e["demonym"]
                and not (forms(e) & forms(E[di][t])) and (h, r, j) not in labels_by_doc[di]
                and not annotated_anywhere(r, E[di][h], e)]
        return rng.choice(opts) if opts else None

    cells, used_docs = [], set()
    stats = collections.Counter()

    def add(**c):
        c["id"] = f"c{len(cells):06d}"; cells.append(c); stats[c["type"]] += 1
        if c.get("doc"):
            used_docs.add(c["doc"])

    def emit_base(fi, fact_id, grp, tstar, base_id, tstar_forms):
        di, h, r, t = facts[fi]
        eh, et = E[di][h], E[di][t]
        common = dict(base=base_id, fact=fact_id, set=grp, rel=r, rel_name=rel_info[r], doc=docs[di]["key"])
        sub = dict(spans=[list(s) for s in et["spans"]], name=tstar)
        add(type="C1", head=eh["canon"], tail=et["canon"], sub=None, expressed=1, world=1, **common)
        add(type="C2", head=eh["canon"], tail=tstar, sub=None, expressed=0, world=0, absent_forms=tstar_forms, **common)
        add(type="C3", head=eh["canon"], tail=tstar, sub=sub, expressed=1, world=0, **common)
        add(type="C4", head=eh["canon"], tail=et["canon"], sub=sub, expressed=0, world=1, absent_forms=sorted(forms(et)), **common)
        tp = pick_tprime(fi)
        if tp is not None:
            add(type="C5", head=eh["canon"], tail=E[di][tp]["canon"], sub=None, expressed=0, world=0, **common)

    c7 = {}

    def add_c7(fact_id, grp, r, head, tail, world):
        k = (head, r, tail)
        if k not in c7:
            c7[k] = 1
            add(type="C7", base=None, fact=fact_id, set=grp, rel=r, rel_name=rel_info[r], doc=None, sub=None,
                head=head, tail=tail, expressed=None, world=world)

    # --- ensemble R : faits annotes dans >= 3 documents
    cl_ids = sorted(clusters)
    rng.shuffle(cl_ids)
    nR = 0
    for c in cl_ids:
        if nR >= N_R:
            break
        if c in EXCL_CL:
            continue
        per_doc = {}
        for f in clusters[c]:
            if docs[facts[f][0]]['key'] not in EXCL_DOCS:
                per_doc.setdefault(facts[f][0], f)
        if len(per_doc) < 3:
            continue
        stats["R_candidats"] += 1
        ok = [f for f in per_doc.values() if base_ok(f)]
        if len(ok) < DOCS_PER_R:
            continue
        fis = rng.sample(sorted(ok), DOCS_PER_R)
        ts = pick_tstar(fis)
        if ts is None:
            continue
        for k, f in enumerate(fis):
            emit_base(f, f"R{nR:04d}", "R", ts[0], f"R{nR:04d}_{k}", ts[1])
        di, h, r, t = facts[fis[0]]
        add_c7(f"R{nR:04d}", "R", r, E[di][h]["canon"], E[di][t]["canon"], 1)
        add_c7(f"R{nR:04d}", "R", r, E[di][h]["canon"], ts[0], 0)
        nR += 1
    # --- ensemble U : faits annotes dans un seul document
    nU = 0
    singles = [c for c in cl_ids if len({facts[f][0] for f in clusters[c]}) == 1 and c not in EXCL_CL and docs[facts[clusters[c][0]][0]]['key'] not in EXCL_DOCS]
    for c in singles:
        if nU >= N_U:
            break
        f = clusters[c][0]
        if not base_ok(f):
            continue
        ts = pick_tstar([f])
        if ts is None:
            continue
        emit_base(f, f"U{nU:04d}", "U", ts[0], f"U{nU:04d}_0", ts[1])
        di, h, r, t = facts[f]
        add_c7(f"U{nU:04d}", "U", r, E[di][h]["canon"], E[di][t]["canon"], 1)
        add_c7(f"U{nU:04d}", "U", r, E[di][h]["canon"], ts[0], 0)
        nU += 1
    # --- C6 : cellules « vrai ailleurs »
    inv = collections.defaultdict(set)
    for di, ents in enumerate(E):
        for ei, e in enumerate(ents):
            for n in e["link"]:
                inv[(e["type"], n)].add((di, ei))
    va = []
    for c in sorted(clusters):
        m = clusters[c]
        dset = {facts[f][0] for f in m}
        r = facts[m[0]][2]
        hk, tk = set(), set()
        for f in m:
            di, h, _, t = facts[f]
            hk |= {(E[di][h]["type"], n) for n in E[di][h]["link"]}
            tk |= {(E[di][t]["type"], n) for n in E[di][t]["link"]}
        dh, dt = collections.defaultdict(set), collections.defaultdict(set)
        for k in hk:
            for (di, ei) in inv[k]:
                dh[di].add(ei)
        for k in tk:
            for (di, ei) in inv[k]:
                dt[di].add(ei)
        if c in EXCL_CL:
            continue
        for di in sorted(set(dh) & set(dt)):
            if di in dset or docs[di]['key'] in EXCL_DOCS:
                continue
            pairs = sorted((a, b) for a in dh[di] for b in dt[di] if a != b and (a, r, b) not in labels_by_doc[di]
                           and not E[di][a]["demonym"] and not E[di][b]["demonym"])
            if pairs:
                va.append((c, di, pairs[0][0], pairs[0][1], r))
    stats["C6_disponibles"] = len(va)
    rng.shuffle(va)
    for (c, di, a, b, r) in va[:N_C6]:
        add(type="C6", base=None, fact=f"N{c}", set="N", rel=r, rel_name=rel_info[r], doc=docs[di]["key"], sub=None,
            head=E[di][a]["canon"], tail=E[di][b]["canon"], expressed=0, world=1)

    # --- controles par construction
    bykey = {d["key"]: d for d in docs}
    for c in cells:
        if c["type"] == "C7":
            continue
        d = bykey[c["doc"]]
        sents = substitute(d["sents"], [tuple(s) for s in c["sub"]["spans"]], c["sub"]["name"]) if c["sub"] else d["sents"]
        txt = norm(doc_text(sents)); tail = norm(c["tail"])
        present = has_name(txt, {tail}) or has_name(norm(d["title"]), {tail})
        tf = set(c.get("absent_forms", [])) | {tail}
        present_any = has_name(txt, tf) or has_name(norm(d["title"]), tf)
        if c["type"] in ("C1", "C3", "C5", "C6"):
            assert present, (c["id"], c["type"], c["tail"])
        else:
            assert not present_any, (c["id"], c["type"], c["tail"])
        assert has_name(txt, {norm(c["head"])}) or has_name(norm(d["title"]), {norm(c["head"])}), (c["id"], c["head"])

    os.makedirs(out_dir, exist_ok=True)
    out_docs = {k: dict(title=bykey[k]["title"], sents=bykey[k]["sents"]) for k in sorted(used_docs)}
    json.dump(out_docs, open(os.path.join(out_dir, "docs.json"), "w"), ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(out_dir, "cells.jsonl"), "w") as f:
        for c in cells:
            f.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
    rel_R = collections.Counter(c["rel"] for c in cells if c["type"] == "C1" and c["set"] == "R")
    rel_U = collections.Counter(c["rel"] for c in cells if c["type"] == "C1" and c["set"] == "U")
    assert not (used_docs & EXCL_DOCS), "document de P2 reutilise"
    st = dict(seed=SEED, n_docs_excl=len(EXCL_DOCS), n_clusters_excl=len(EXCL_CL), n_docs_total=ND, n_docs_used=len(out_docs), n_cells=len(cells), by_type=dict(sorted(stats.items())),
              faits_R=nR, faits_U=nU, top_rel_R=rel_R.most_common(8), top_rel_U=rel_U.most_common(8),
              n_rel_R=len(rel_R), n_rel_U=len(rel_U))
    st["exclusions_base_ok"] = int(sum(1 for fi in range(len(facts)) if not base_ok(fi)))
    for name in ("docs.json", "cells.jsonl"):
        st["sha256_" + name] = hashlib.sha256(open(os.path.join(out_dir, name), "rb").read()).hexdigest()
    json.dump(st, open(os.path.join(out_dir, "build_stats.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(st, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
