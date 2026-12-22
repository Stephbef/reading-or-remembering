#!/usr/bin/env python3
"""P5 : conversion de DWIE (Zaporojets et al., 2021) au format de Re-DocRED utilise par les constructeurs P2-P4b.

Entree : dossier des 802 fichiers DW_*.json (annotations + contenu telecharge). Sortie (dossier) :
  train_revised.json (702 articles « train »), dev_revised.json (vide), test_revised.json (100 articles « test ») ;
  les noms de fichiers sont ceux qu'attendent les constructeurs existants (adaptateur de format, pas des donnees Re-DocRED) ;
  rel_info.json (predicat DWIE -> libelle lisible) ; aliases.json (lien Wikipedia d'un lieu -> formes de ses gentiles dans le corpus).
Regles :
  - titre = premiere ligne du contenu ; texte = lignes suivantes, decoupe en phrases puis en jetons (suites sans espace), les bornes des mentions
    etant toujours des bornes de jetons et jamais coupees par une fin de phrase ;
  - mentions nommees seulement (au moins une majuscule) : les mentions nominales de DWIE (« the league ») ne sont ni des noms a
    substituer ni des formes a controler ;
  - entites retenues : concepts etiquetes type::entity ayant au moins une mention nommee dans le texte (hors titre) ;
  - relations retenues : predicats de REL (ni les relations derivees « -x », ni gpe0/1/2, vs, won_vs, is_meeting) ;
  - gentiles (relations gpe0/gpe1/gpe2, ex. « German » -> Germany) : conserves comme sommets marques demonym_of, pour les controles
    d'absence et le renommage ; jamais cibles de relation.
Deterministe."""
import json, os, re, sys, glob, collections, hashlib

REL = {
    "based_in0": "based in (country)", "based_in1": "based in (region)", "based_in2": "based in (city)",
    "in0": "located in (country)", "in1": "located in (region)", "in2": "located in (city)",
    "citizen_of": "citizen of", "member_of": "member of", "agent_of": "agent of", "head_of": "head of",
    "agency_of": "agency of", "player_of": "player of", "head_of_state": "head of state of", "head_of_gov": "head of government of",
    "minister_of": "minister of", "part_of": "part of", "created_by": "created by", "event_in0": "event held in (country)",
    "event_in1": "event held in (region)", "event_in2": "event held in (city)", "award_received": "award received",
    "institution_of": "institution of", "ministry_of": "ministry of", "coach_of": "coach of", "spouse_of": "spouse of",
    "directed_by": "directed by", "spokesperson_of": "spokesperson of", "plays_in": "actor in", "product_of": "product of",
    "parent_of": "parent of", "child_of": "child of", "signed_by": "signed by", "character_in": "character in", "law_of": "law of",
    "mayor_of": "mayor of", "advisor_of": "advisor of", "royalty_of": "royalty of", "founder_of": "founder of", "sibling": "sibling of",
    "played_by": "played by", "brand_of": "brand of", "appears_in": "competes in",
}
DEMONYM = {"gpe0", "gpe1", "gpe2"}
FTYPES = ["gpe0", "gpe1", "gpe2", "person", "organization", "location", "event", "misc", "other"]
COARSE = {"gpe0": "LOC", "gpe1": "LOC", "gpe2": "LOC", "location": "LOC", "person": "PER", "organization": "ORG",
          "event": "MISC", "misc": "MISC", "other": "MISC"}
ABBR = re.compile(r"(?:\b(?:[A-Z]\.){1,4}|\b(?:Mr|Mrs|Ms|Dr|St|Jr|Sr|Prof|Gen|Col|Lt|Sgt|Gov|Sen|Rep|Rev|No|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|Inc|Co|Corp|Ltd|vs|approx|ca)\.)$")
TOK = re.compile(r"\S+", re.UNICODE)      # jetons = suites sans espace (coupees en plus aux bornes des mentions) : texte proche de l'original


def norm(s):
    return " ".join(re.findall(r"\w+", s.lower()))


def ftype(tags):
    ts = {t[6:] for t in tags if t.startswith("type::")}
    return next((f for f in FTYPES if f in ts), "other")


def split_sentences(line, lo, protected):
    """Positions (absolues) de debut de phrase dans une ligne commencant a lo ; jamais a l'interieur d'une mention."""
    starts = [lo]
    for m in re.finditer(r"([.!?][\"”’)]?)(\s+)(?=[\"“‘(]?[A-Z0-9])", line):
        cut = lo + m.end()
        head = line[:m.start(2)]
        if ABBR.search(head.rstrip("\"”’)")):
            continue
        if any(a < cut < b for a, b in protected):
            continue
        starts.append(cut)
    return starts


def tokenize(text, lo, hi, bounds):
    """Jetons de text[lo:hi] (positions absolues), coupes aussi a chaque borne de mention."""
    cuts = sorted({lo, hi} | {b for b in bounds if lo < b < hi})
    toks = []
    for a, b in zip(cuts, cuts[1:]):
        for m in TOK.finditer(text, a, b):
            toks.append((m.start(), m.end()))
    return toks


def convert(d):
    text = d["content"]
    first_nl = text.find("\n")
    title_end = first_nl if first_nl >= 0 else len(text)
    title = text[:title_end].strip()
    C = {c["concept"]: c for c in d["concepts"]}
    ment = [m for m in d["mentions"] if m["begin"] >= title_end + 1 and m["end"] <= len(text)
            and any(ch.isupper() for ch in m["text"])]      # mentions nommees seulement (DWIE annote aussi « the league », « the council »)
    protected = [(m["begin"], m["end"]) for m in ment]
    bounds = {x for m in ment for x in (m["begin"], m["end"])}
    sents_pos = []                                          # liste de listes de (debut, fin) de jetons
    pos = title_end + 1
    for line in text[title_end + 1:].split("\n"):
        lo, hi = pos, pos + len(line)
        if line.strip():
            st = split_sentences(line, lo, protected) + [hi]
            for a, b in zip(st, st[1:]):
                toks = tokenize(text, a, b, bounds)
                if toks:
                    sents_pos.append(toks)
        pos = hi + 1
    tok_at_start, tok_at_end = {}, {}
    for si, toks in enumerate(sents_pos):
        for ti, (a, b) in enumerate(toks):
            tok_at_start[a] = (si, ti); tok_at_end[b] = (si, ti)
    sents = [[text[a:b] for a, b in toks] for toks in sents_pos]
    # --- sommets
    by_concept = collections.defaultdict(list)
    lost = 0
    for m in ment:
        s, e = tok_at_start.get(m["begin"]), tok_at_end.get(m["end"])
        if s is None or e is None or s[0] != e[0]:
            lost += 1; continue
        by_concept[m["concept"]].append((s[0], s[1], e[1] + 1, m["text"]))
    dem_of = {}
    for r in d["relations"]:
        if r["p"] in DEMONYM:
            dem_of[r["s"]] = r["o"]
    keep = [cid for cid in sorted(by_concept) if "type::entity" in C[cid]["tags"] or cid in dem_of]
    idx = {cid: k for k, cid in enumerate(keep)}
    vs = []
    for cid in keep:
        c = C[cid]; ft = ftype(c["tags"])
        vs.append([dict(name=t, sent_id=s, pos=[a, b], type=COARSE.get(ft, "MISC"), ftype=ft, link=c.get("link"), cid=cid,
                        demonym_of=None) for s, a, b, t in by_concept[cid]])
    for cid, tgt in dem_of.items():
        if cid in idx:
            for m in vs[idx[cid]]:
                m["demonym_of"] = idx.get(tgt, -1)
    labels, seen = [], set()
    for r in d["relations"]:
        p = r["p"]
        if p in REL and r["s"] in idx and r["o"] in idx and r["s"] not in dem_of and r["o"] not in dem_of and r["s"] != r["o"]:
            k = (idx[r["s"]], p, idx[r["o"]])
            if k not in seen:
                seen.add(k); labels.append(dict(h=k[0], r=p, t=k[2], evidence=[]))
    return dict(title=title, sents=sents, vertexSet=vs, labels=labels, dwie_id=d["id"]), lost


def main(src, out):
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(src, "DW_*.json")))
    raw = [json.load(open(f, encoding="utf-8")) for f in files]
    split = {"train": [], "dev": [], "test": []}
    stats = collections.Counter()
    alias = collections.defaultdict(set)
    for d in raw:
        C = {c["concept"]: c for c in d["concepts"]}
        for r in d["relations"]:
            if r["p"] in DEMONYM and C[r["o"]].get("link"):
                for m in d["mentions"]:
                    if m["concept"] == r["s"]:
                        alias[C[r["o"]]["link"]].add(norm(m["text"]))
        conv, lost = convert(d)
        stats["mentions_perdues"] += lost
        stats["relations_retenues"] += len(conv["labels"])
        stats["sommets"] += len(conv["vertexSet"])
        split["test" if "test" in d["tags"] else "train"].append(conv)
    for s, lst in split.items():
        json.dump(lst, open(os.path.join(out, f"{s}_revised.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    json.dump(REL, open(os.path.join(out, "rel_info.json"), "w"), indent=1)
    json.dump({k: sorted(v) for k, v in sorted(alias.items())}, open(os.path.join(out, "aliases.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    st = dict(n_docs={k: len(v) for k, v in split.items()}, **stats, n_alias_lieux=len(alias))
    for f in sorted(os.listdir(out)):
        if f.endswith(".json") and f != "convert_stats.json":
            st["sha256_" + f] = hashlib.sha256(open(os.path.join(out, f), "rb").read()).hexdigest()
    json.dump(st, open(os.path.join(out, "convert_stats.json"), "w"), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
