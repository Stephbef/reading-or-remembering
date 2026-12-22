#!/usr/bin/env python3
"""P4-a : construction hors ligne des relectures sous renommage (Re-DocRED, cellules de P2, perimetre sans gentiles).

Variantes (invite strict partout) :
  V1  tete seule -> nom fictif                               (comparable au masque « Entity A » de P3)
  V2a, V2b, V2c  tete et queue presente -> noms fictifs       (trois tirages independants de noms)
  V3  toutes les entites du document -> noms fictifs
  V4  tete et queue presente -> marqueurs types (« Person A », « Location B »)
  PR  sonde sans document de l'enonce renomme de V2a (verifie que la croyance est nulle)
La queue n'est renommee que si elle a des mentions dans le document (C1, C3, C5, C6) ; pour C2 et C4 elle est absente
par construction et l'enonce garde la valeur reelle. La substitution de P2 (C3, C4) est conservee, sauf pour la queue de
C3 dont les empans recoivent le nom fictif a la place de t*.
"""
import argparse, json, os, random, re, collections, sys, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p2a_common import is_demonym
from p3_common import sha256

SEED = 20261220
A = ["Mir", "Tob", "El", "Od", "Len", "Var", "Kes", "Bran", "Hal", "Ren", "Ost", "Alm", "Dor", "Fen", "Yar", "Ulm", "Sav", "Ned", "Pir", "Jor"]
B = ["a", "ias", "sa", "ile", "na", "ek", "on", "ik", "el", "ora", "in", "us"]
L1 = ["Halv", "Renk", "Brann", "March", "Okaf", "Velt", "Dross", "Kiel", "Morv", "Tarn", "Quill", "Brev", "Stenn", "Lod", "Harc", "Ysk"]
L2 = ["orsen", "nick", "etti", "or", "ane", "en", "mark", "ovic", "well", "ari", "by", "ac", "ou", "strom"]
P1 = ["Varth", "Quess", "Alm", "Ostr", "Norl", "Kess", "Brev", "Dunm", "Felg", "Hald", "Ister", "Jorv", "Lym", "Morv", "Pell", "Rav", "Skar", "Tolv", "Ulv", "Wend"]
P2 = ["olm", "ant", "era", "avia", "andia", "el", "ik", "ora", "ane", "holt", "mere", "ford", "grad", "ia", "ton", "stad"]
ORG = ["Group", "Institute", "Company", "Society", "Union", "Works", "Press", "Council"]
M1 = ["Glass", "Winter", "Paper", "Silver", "Hollow", "Amber", "Quiet", "Northern", "Crimson", "Salt"]
M2 = ["Orchard", "Ledger", "Harbour", "Latch", "Meridian", "Lantern", "Causeway", "Almanac", "Vesper", "Tide"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
TYPEWORD = {"PER": "Person", "ORG": "Organization", "LOC": "Location", "TIME": "Date", "NUM": "Number", "MISC": "Entity"}


def fict(typ, surface, rng):
    """Nom fictif plausible pour le type ; None si la valeur ne peut pas etre changee (date ou nombre sans chiffre)."""
    if typ == "PER":
        return f"{rng.choice(A)}{rng.choice(B)} {rng.choice(L1)}{rng.choice(L2)}"
    if typ == "LOC":
        return f"{rng.choice(P1)}{rng.choice(P2)}"
    if typ == "ORG":
        return f"{rng.choice(P1)}{rng.choice(P2)} {rng.choice(ORG)}"
    if typ == "MISC":
        return f"The {rng.choice(M1)} {rng.choice(M2)}" if len(surface.split()) >= 2 else f"{rng.choice(P1)}{rng.choice(P2)}"
    shift = rng.choice([-1, 1]) * rng.randint(7, 60)
    def num(m):
        s = m.group(0)
        if len(s) == 4 and 1000 <= int(s) <= 2100:
            return str(int(s) + shift)
        new = s
        for _ in range(20):
            new = str(rng.randint(1, 9)) + "".join(str(rng.randint(0, 9)) for _ in s[1:])
            if new != s and (len(s) > 2 or int(new) <= 28):
                break
        return new
    out = re.sub(r"\d+", num, surface)
    out = re.sub(r"\b(" + "|".join(MONTHS) + r")\b", lambda m: rng.choice([x for x in MONTHS if x != m.group(0)]), out)
    return out if out != surface else None


def canon(d, vs):
    raw = [" ".join(d["sents"][m["sent_id"]][m["pos"][0]:m["pos"][1]]) for m in vs]
    return max(raw, key=len), raw


def spans_of(vs):
    return [(m["sent_id"], m["pos"][0], m["pos"][1]) for m in vs]


def overlap(a, b):
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def title_ren(title, pairs):
    """pairs : [(liste de formes de surface, nom de remplacement)] ; formes les plus longues d'abord."""
    forms = sorted({(f, n) for fs, n in pairs for f in fs if len(f) >= 2}, key=lambda x: (-len(x[0]), x[0], x[1]))   # ordre total : deterministe quel que soit PYTHONHASHSEED
    t = title
    for f, n in forms:
        t = re.sub(rf"(?<!\w){re.escape(f)}(?!\w)", n, t)
    return t


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--p2", required=True); ap.add_argument("--redocred", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    docs = json.load(open(os.path.join(a.p2, "docsR.json")))
    cells = [json.loads(l) for l in open(os.path.join(a.p2, "cellsP2.jsonl"))]
    src = {s: json.load(open(os.path.join(a.redocred, f"{s}_revised.json"))) for s in ("train", "dev", "test")}
    st = collections.Counter(); out = []
    for c in cells:
        if c["doc"] is None or is_demonym(c["head"]) or is_demonym(c["tail"]) or (c["sub"] and is_demonym(c["sub"]["name"])):
            continue
        split, i = c["doc"].split(":"); d = src[split][int(i)]
        V = [(canon(d, vs), spans_of(vs), collections.Counter(m["type"] for m in vs).most_common(1)[0][0]) for vs in d["vertexSet"]]
        hi = next((k for k, ((cn, raw), sp, ty) in enumerate(V) if cn == c["head"]), None)
        if hi is None:
            st["exclu_tete_introuvable"] += 1; continue
        sub = [tuple(s) for s in c["sub"]["spans"]] if c["sub"] else []
        if c["type"] == "C3":
            ti = next((k for k, (_, sp, _) in enumerate(V) if set(sp) & set(sub)), None)          # sommet de la valeur d'origine t
        elif c["type"] in ("C1", "C5", "C6"):
            ti = next((k for k, ((cn, raw), sp, ty) in enumerate(V) if cn == c["tail"]), None)
            if ti is None:
                ti = next((k for k, ((cn, raw), sp, ty) in enumerate(V) if c["tail"] in raw), None)
        else:
            ti = None
        if c["type"] in ("C1", "C3", "C5", "C6") and ti is None:
            st["exclu_queue_introuvable_" + c["type"]] += 1; continue
        if ti == hi or any(overlap(x, y) for x in V[hi][1] for y in (V[ti][1] if ti is not None else [])) or any(overlap(x, y) for x in V[hi][1] for y in sub):
            st["exclu_chevauchement"] += 1; continue

        def make(vid, ren, placeholders=None):
            """ren : {indice de sommet: nom}. Retourne la cellule ou None."""
            repl, used, pairs = [], [], []
            for k, name in ren.items():
                for sp in V[k][1]:
                    if any(overlap(sp, u) for u in used):
                        continue
                    used.append(sp); repl.append([sp[0], sp[1], sp[2], name])
                pairs.append((V[k][0][1], name))
            for sp in sub:                                              # substitution de P2 pour les empans non renommes
                if not any(overlap(sp, u) for u in used):
                    used.append(sp); repl.append([sp[0], sp[1], sp[2], c["sub"]["name"]])
            head = ren[hi]
            tail = ren[ti] if (ti is not None and ti in ren) else c["tail"]
            return dict(id=f"{c['id']}_{vid}", orig=c["id"], var=vid, fact=c["fact"], type=c["type"], doc=c["doc"], repl=repl,
                        title=title_ren(docs[c["doc"]]["title"], pairs), head=head, tail=tail, rel_name=c["rel_name"], kind="vote")

        ok = True; made = []
        for vid in ("V1", "V2a", "V2b", "V2c", "V3", "V4"):
            rng = random.Random(int(hashlib.md5(f"{SEED}|{c['id']}|{vid}".encode()).hexdigest(), 16))
            existing = {cn.lower() for (cn, raw), _, _ in V} | {r.lower() for (cn, raw), _, _ in V for r in raw}
            def fresh(k):
                for _ in range(30):
                    n = fict(V[k][2], V[k][0][0], rng)
                    if n is None:
                        return None
                    if n.lower() not in existing:
                        existing.add(n.lower()); return n
                return None
            if vid == "V4":
                ren = {hi: f"{TYPEWORD[V[hi][2]]} A"}
                if ti is not None:
                    ren[ti] = f"{TYPEWORD[V[ti][2]]} B"
            else:
                ks = [hi] + ([ti] if (ti is not None and vid != "V1") else [])
                if vid == "V3":
                    ks += [k for k in range(len(V)) if k not in ks]
                ren = {}
                for k in ks:
                    n = fresh(k)
                    if n is None and k in (hi, ti):
                        ok = False; break
                    if n is not None:
                        ren[k] = n
                if not ok:
                    break
            made.append(make(vid, ren))
        if not ok:
            st["exclu_valeur_non_renommable"] += 1; continue
        out += made
        if ti is not None:
            v2 = next(m for m in made if m["var"] == "V2a")
            out.append(dict(id=f"{c['id']}_PR", orig=c["id"], var="PR", fact=c["fact"], type=c["type"], doc=None, repl=[], title=None,
                            head=v2["head"], tail=v2["tail"], rel_name=c["rel_name"], kind="vote"))
        st["cellules_" + c["type"]] += 1
    with open(os.path.join(a.out, "cells4.jsonl"), "w") as f:
        for c in out:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    st = dict(sorted(st.items())); st["n_cells4"] = len(out); st["seed"] = SEED
    st["sha256_cells4.jsonl"] = sha256(os.path.join(a.out, "cells4.jsonl"))
    json.dump(st, open(os.path.join(a.out, "build_stats4.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(st, ensure_ascii=False))


if __name__ == "__main__":
    main()
