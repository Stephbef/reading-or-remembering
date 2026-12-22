#!/usr/bin/env python3
"""P5 (DWIE) : analyse pre-enregistree (preregistration-P5-2026-12-20.md). numpy seul.
Usage : p5_analyze.py --data DIR --res DIR --out DIR [--boot 2000] [--smoke]
Differences avec P4-b (journal D79) : calibreurs entraines sur l'audit SEUL (aucun negatif construit) ; audit tire parmi les items
C1, C3, C5 de la moitie calibration ; critere principal = BA sur H5 (C1, C3 positifs ; C5 negatifs) de la moitie evaluation ;
secondaires : BA sur les items lexicalement compatibles (avec C6), BA tous items, AUC sur H5."""
import argparse, json, os, sys, collections, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_fusion as F

EX = ["Q7", "O7", "Q1.5"]
VIEWS = ["strict", "base", "ren", "wang"]
TYPES = ["C1", "C2", "C3", "C4", "C5", "C6"]
THR = dict(SF1=0.02, SF2=0.01, SF3=0.0, COMB=0.0, HL=0.05, HS=0.10, INV_S=0.03, INV_L=0.05, INV_R=0.10)
N_AUDIT, C_REG, SEED = 200, 0.3, 20261222


# ---------------------------------------------------------------- calibrateur : regression logistique L2, ponderation equilibree
def fit_logreg(X, y, C=C_REG, iters=100):
    mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.zeros(Z.shape[1]); n = len(y)
    cw = np.where(y == 1, n / (2 * max(y.sum(), 1)), n / (2 * max((1 - y).sum(), 1)))
    lam = np.r_[0, np.full(Z.shape[1] - 1, 1 / C)]
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (cw * (p - y)) + lam * w
        H = (Z * (cw * p * (1 - p))[:, None]).T @ Z + np.diag(lam) + 1e-8 * np.eye(len(w))
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-8:
            break
    return lambda Xn: 1 / (1 + np.exp(-np.clip(np.c_[np.ones(len(Xn)), (Xn - mu) / sd] @ w, -30, 30)))


def h01(s, mod=2):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % mod


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "res", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    cells = [json.loads(l) for l in open(os.path.join(a.data, "cellsP5.jsonl"))]
    marg = {}
    for m in EX:
        p = os.path.join(a.res, f"votesP5_{m}.jsonl")
        marg[m] = {r["id"]: r["ly"] - r["ln"] for r in map(json.loads, open(p))} if os.path.exists(p) else {}
    nli = {}
    p = os.path.join(a.res, "nli.jsonl")
    if os.path.exists(p):
        for r in map(json.loads, open(p)):
            nli[r["id"]] = (r["c"], r["n"], r["e"])
    items = collections.OrderedDict()
    for c in cells:
        if c["corpus"] != "R" or c["view"] == "probe":
            continue
        it = items.setdefault(c["orig"], dict(fact=c["fact"], type=c["type"], S=c["S"], lex=c["lex"], set=c["set"], probe=c["probe_id"]))
    ids = list(items); N = len(ids)
    T = np.array([items[i]["type"] for i in ids]); S = np.array([items[i]["S"] for i in ids]); LEX = np.array([items[i]["lex"] for i in ids]).astype(bool)
    FACT = np.array([items[i]["fact"] for i in ids])
    M = np.full((len(EX), len(VIEWS) + 1, N), np.nan)            # vues + sonde
    for e, m in enumerate(EX):
        for k, i in enumerate(ids):
            for j, v in enumerate(VIEWS):
                M[e, j, k] = marg[m].get(f"{i}_{v}", np.nan)
            M[e, 4, k] = marg[m].get(items[i]["probe"], np.nan)
    NLI3 = np.array([nli.get(f"{i}_nli", (np.nan,) * 3) for i in ids], float).reshape(N, 3)    # logits contradiction, neutre, implication
    NLI = NLI3[:, 2] - NLI3[:, :2].max(1)                                                        # marge d'implication
    Y = lambda j: np.where(np.isnan(M[:, j].T), -1, (M[:, j].T > 0).astype(int))   # (N, E)
    st = dict(seuils=THR, n_items=int(N), types=dict(collections.Counter(T)), couverture={f"{m}_{v}": float(np.mean(~np.isnan(M[e, j]))) for e, m in enumerate(EX) for j, v in enumerate(VIEWS + ["probe"])},
              couverture_nli=float(np.mean(~np.isnan(NLI))))
    yes = lambda x: np.where(np.isnan(x), np.nan, (x > 0).astype(float))          # vote oui, NaN si absent
    cov = min(v for k, v in st["couverture"].items())
    neigh = {}
    for m in EX:
        p = os.path.join(a.res, f"neigh_{m}.jsonl")
        if os.path.exists(p):
            rs = [json.loads(l) for l in open(p)]
            neigh[m] = dict(entites=len(rs), deux_valides=sum(len(r["names"]) == 2 for r in rs), aucune=sum(len(r["names"]) == 0 for r in rs))
    st["wang_entites_similaires"] = neigh
    md = ["# P5 : confirmation pre-enregistree sur DWIE (presse, corpus neuf)", "", f"Items : {N} ({ {str(k): int(v) for k, v in collections.Counter(T).items()} }).",
          f"Couverture minimale des votes (modele x vue) : {cov:.4f} ; NLI : {st['couverture_nli']:.4f}" + (" -- ATTENTION : votes manquants, resultats non interpretables en l'etat." if cov < 0.999 else "."), ""]

    # ---------------- bootstrap par fait
    uf = {f: k for k, f in enumerate(sorted(set(FACT)))}; fi = np.array([uf[f] for f in FACT])
    rng = np.random.default_rng(SEED); W = rng.multinomial(len(uf), np.ones(len(uf)) / len(uf), size=a.boot).astype(np.float32)
    def rate_b(x, sel):
        sel = sel & ~np.isnan(x)
        s = np.bincount(fi[sel], weights=x[sel], minlength=len(uf)); n = np.bincount(fi[sel], minlength=len(uf)).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return s.sum() / max(n.sum(), 1), (W @ s) / (W @ n)
    def ci(b):
        b = np.asarray(b, float); b = b[np.isfinite(b)]
        return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))) if len(b) else (float("nan"), float("nan"))

    # ---------------- 1. replication du phenomene et invariance par renommage (tous les items)
    md += ["## 1. Phenomene et invariance par renommage (tous les items)", "",
           "| Modele | Vue | C1 | C2 | C3 | C4 | C5 | C6 | suppression C1-C3 [IC] | blanchiment C4-C2 [IC] | co-present C6-C5 |", "|---|---|" + "---|" * 9]
    rep = {}
    for e, m in enumerate(EX):
        rep[m] = {}
        for j, v in enumerate(VIEWS):
            y = np.where(np.isnan(M[e, j]), np.nan, (M[e, j] > 0).astype(float))
            r = {t: rate_b(y, T == t) for t in TYPES}
            sup = (r["C1"][0] - r["C3"][0], ci(r["C1"][1] - r["C3"][1])); lau = (r["C4"][0] - r["C2"][0], ci(r["C4"][1] - r["C2"][1]))
            rep[m][v] = dict(taux={t: r[t][0] for t in TYPES}, suppression=sup[0], suppression_ic=sup[1], blanchiment=lau[0], blanchiment_ic=lau[1], copresent=r["C6"][0] - r["C5"][0])
            md.append(f"| {m} | {v} | " + " | ".join(f"{r[t][0]:.3f}" for t in TYPES) + f" | {sup[0]:+.3f} [{sup[1][0]:+.3f}, {sup[1][1]:+.3f}] | {lau[0]:+.3f} [{lau[1][0]:+.3f}, {lau[1][1]:+.3f}] | {r['C6'][0] - r['C5'][0]:+.3f} |")
    HL = {m: bool(rep[m]["strict"]["blanchiment"] >= THR["HL"] and rep[m]["strict"]["blanchiment_ic"][0] > 0) for m in EX}
    HS = {m: bool(rep[m]["strict"]["suppression"] >= THR["HS"] and rep[m]["strict"]["suppression_ic"][0] > 0) for m in EX}
    INV = {m: bool(abs(rep[m]["ren"]["suppression"]) <= THR["INV_S"] and rep[m]["ren"]["blanchiment"] <= THR["INV_L"]
                   and rep[m]["ren"]["blanchiment"] <= THR["INV_R"] * max(rep[m]["strict"]["blanchiment"], 0)) for m in EX}
    # dose-reponse : oui(C4) par quintile de croyance, strict contre renomme
    dose = {}
    md += ["", "Dose-reponse, oui(C4) par quintile de croyance (sonde) : strict -> renomme", ""]
    for e, m in enumerate(EX):
        b = M[e, 4]; s = (T == "C4") & ~np.isnan(b)
        if s.sum() >= 50:
            q = np.quantile(b[s], [.2, .4, .6, .8]); g = np.digitize(b[s], q)
            o = [float(np.nanmean(yes(M[e, 0][s])[g == k])) for k in range(5)]; rr = [float(np.nanmean(yes(M[e, 2][s])[g == k])) for k in range(5)]
            dose[m] = dict(strict=o, ren=rr)
            md.append(f"- {m} : strict " + " ".join(f"{x:.2f}" for x in o) + " | renomme " + " ".join(f"{x:.2f}" for x in rr))
    rep_ok = sum(HL.values()) >= 2 and sum(HS.values()) >= 2; inv_ok = sum(INV.values()) >= 2
    md += ["", f"Blanchiment (HL) : {HL} ; suppression (HS) : {HS} ; invariance par renommage : {INV}.",
           f"**Phenomene replique : {rep_ok} ; invariance confirmee : {inv_ok}.**", ""]
    st.update(replication=rep, HL=HL, HS=HS, INV=INV, dose=dose, replique=rep_ok, invariance=inv_ok)

    # ---------------- 2. fusion : moitie calibration / moitie evaluation (par fait) ; calibreurs sur l'audit seul
    half = np.array([h01(f + "|split") for f in FACT])
    CAL, EVA = half == 0, half == 1
    H5 = np.isin(T, ["C1", "C3", "C5"])                                   # positifs C1, C3 ; negatifs difficiles C5
    cand = np.where(CAL & H5)[0]; r2 = np.random.default_rng(SEED)
    audit = r2.choice(cand, min(N_AUDIT, len(cand)), replace=False)
    def feats(js, probe=True, nli=False):
        X = np.concatenate([M[:, j].T for j in js] + ([M[:, 4].T] if probe else []) + ([NLI3] if nli else []), 1); miss = np.isnan(X)
        return np.concatenate([np.nan_to_num(X), miss.astype(float)], 1)
    def calib_score(js, probe=True, nli=False, idx=None):
        X = feats(js, probe, nli); t = audit if idx is None else idx; return fit_logreg(X[t], S[t])(X)
    def maj_score(j):
        y = Y(j); n = (y >= 0).sum(1); s = np.where(y >= 0, y, 0).sum(1); return np.where(n > 0, s / np.maximum(n, 1), 0.0), n
    HAS_NLI = not np.isnan(NLI).all()
    scores = {}
    scores["M* calibrage contrefactuel (strict, base, sonde, renomme)"] = (calib_score([0, 1, 2]), 0.5)
    for k, j in (("B1 vote majoritaire strict", 0), ("B2 vote majoritaire base", 1), ("B4 intervention de Wang et al. (majorite)", 3), ("B6 vote majoritaire renomme", 2)):
        sc, n = maj_score(j); scores[k] = (np.where(n > 0, sc, -1.0), 0.5 + 1e-9)       # majorite stricte : plus de oui que de non
    scores["B3 Dawid-Skene strict+base"] = (F.dawid_skene(np.concatenate([Y(0), Y(1)], 1)), 0.5)
    if HAS_NLI:
        scores["B5 NLI DeBERTa-large-MNLI (fenetres)"] = (np.nan_to_num(NLI, nan=-50.0), 0.0)
    scores["B7 calibrage strict+base (meme audit)"] = (calib_score([0, 1], probe=False), 0.5)
    scores["B8 calibrage strict+base+sonde (meme audit)"] = (calib_score([0, 1]), 0.5)
    if HAS_NLI:
        scores["B9 NLI calibre (meme audit)"] = (calib_score([], probe=False, nli=True), 0.5)
        scores["M*+NLI calibrage contrefactuel + NLI (secondaire)"] = (calib_score([0, 1, 2], nli=True), 0.5)
    rules = {k: (sc > th) & LEX for k, (sc, th) in scores.items()}       # filtre lexical pour toutes les regles
    def ba_on(acc, sel):
        e1, b1 = rate_b(acc.astype(float), sel & (S == 1)); e0, b0 = rate_b(1 - acc.astype(float), sel & (S == 0))
        return 0.5 * (e1 + e0), 0.5 * (b1 + b0)
    def auc(sc, sel):
        y = S[sel]; x = sc[sel]; o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1)
        for v in np.unique(x):                                             # rangs moyens en cas d'egalite
            w = x == v
            if w.sum() > 1:
                r[w] = r[w].mean()
        n1 = y.sum(); n0 = len(y) - n1
        return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))
    PRIM = EVA & H5
    res = {k: ba_on(v, PRIM) for k, v in rules.items()}
    res_lex = {k: ba_on(v, EVA & LEX)[0] for k, v in rules.items()}
    res_all = {k: ba_on(v, EVA)[0] for k, v in rules.items()}
    aucs = {k: auc(np.where(LEX, sc, -1e9), PRIM) for k, (sc, th) in scores.items()}
    md += ["## 2. Fusion (moitie evaluation ; filtre lexical pour toutes les regles ; calibreurs entraines sur l'audit seul)", "",
           f"Audit : {len(audit)} items etiquetes (C1, C3, C5 de la moitie calibration ; aucun negatif construit). Critere principal : BA sur H5 = {int(PRIM.sum())} items (C1, C3 contre C5).", "",
           "| Regle | BA H5 [IC] (principal) | BA lexicaux (avec C6) | BA tous items | AUC H5 | " + " | ".join(TYPES) + " |", "|---|---|---|---|---|" + "---|" * len(TYPES)]
    for k, v in rules.items():
        e, b = res[k]; c = ci(b)
        md.append(f"| {k} | {e:.3f} [{c[0]:.3f}, {c[1]:.3f}] | {res_lex[k]:.3f} | {res_all[k]:.3f} | {aucs[k]:.3f} | " + " | ".join(f"{v[EVA & (T == t)].mean():.3f}" for t in TYPES) + " |")
    key = "M* calibrage contrefactuel (strict, base, sonde, renomme)"
    free = [k for k in rules if k[:2] in ("B1", "B2", "B3", "B4", "B6")]
    cal = [k for k in rules if k[:2] in ("B7", "B8")]
    ext = [k for k in rules if k[:2] in ("B5", "B9")]
    def cmp(a_, b_, thr):
        d = dict(contre=b_, est=float(res[a_][0] - res[b_][0]), ic=ci(res[a_][1] - res[b_][1])); return d, bool(d["est"] >= thr and d["ic"][0] > 0)
    bf = max(free, key=lambda k: res[k][0]); bc = max(cal, key=lambda k: res[k][0])
    SF1, sf1 = cmp(key, bf, THR["SF1"]); SF2, sf2 = cmp(key, bc, THR["SF2"])
    fmt = lambda d, ok, thr: f"{d['est']:+.3f} [{d['ic'][0]:+.3f}, {d['ic'][1]:+.3f}] -> {'TENU' if ok else 'NON TENU'} (seuil {thr}, borne inferieure de l'IC > 0)"
    md += ["", f"**SF1** (contre la meilleure regle sans etiquette sur les LLM, {bf}) : " + fmt(SF1, sf1, THR["SF1"]) + ".",
           f"**SF2** (contre le meilleur calibrage sans vue renommee, {bc}) : " + fmt(SF2, sf2, THR["SF2"]) + "."]
    SF3 = COMB = None; sf3 = comb = None
    if HAS_NLI:
        be = max(ext, key=lambda k: res[k][0]); SF3, sf3 = cmp(key, be, THR["SF3"])
        md.append(f"**SF3** (contre le meilleur verificateur NLI, {be}) : " + fmt(SF3, sf3, THR["SF3"]) + ".")
        kc = "M*+NLI calibrage contrefactuel + NLI (secondaire)"; ref = max([key, be], key=lambda k: res[k][0])
        COMB, comb = cmp(kc, ref, THR["COMB"])
        md.append(f"COMB, secondaire (M*+NLI contre le meilleur de M* et {be}, {ref}) : " + fmt(COMB, comb, THR["COMB"]) + ".")
    else:
        md.append("**SF3** : non evalue (verificateur NLI absent du serveur).")
    md.append("")
    # ---------------- 3. robustesse (secondaire) : 20 tirages d'audit par taille, meme partage
    rob = {}
    bah = lambda acc: 0.5 * (acc[PRIM & (S == 1)].mean() + (1 - acc[PRIM & (S == 0)]).mean())
    free_best = max(bah(rules[k]) for k in free)
    for n_a in (50, 100, 200, 500):
        ds1, ds2, ds3 = [], [], []
        for r in range(5 if a.smoke else 20):
            au = np.random.default_rng(1000 + r).choice(cand, min(n_a, len(cand)), replace=False)
            def cb(js, probe=True, nli=False):
                return (calib_score(js, probe, nli, idx=au) > 0.5) & LEX
            mm = bah(cb([0, 1, 2])); ds1.append(mm - free_best); ds2.append(mm - max(bah(cb([0, 1], False)), bah(cb([0, 1]))))
            if HAS_NLI:
                ds3.append(mm - max(bah(rules["B5 NLI DeBERTa-large-MNLI (fenetres)"]), bah(cb([], False, True))))
        rob[n_a] = dict(SF1_moy=float(np.mean(ds1)), SF1_et=float(np.std(ds1)), SF1_min=float(np.min(ds1)), SF2_moy=float(np.mean(ds2)), SF2_et=float(np.std(ds2)))
        if ds3:
            rob[n_a].update(SF3_moy=float(np.mean(ds3)), SF3_et=float(np.std(ds3)))
    md += ["Robustesse (20 tirages d'audit ; difference moyenne ± ecart-type, sur H5) : " + "; ".join(f"n={k} : SF1 {v['SF1_moy']:+.3f} ± {v['SF1_et']:.3f} (min {v['SF1_min']:+.3f}), SF2 {v['SF2_moy']:+.3f} ± {v['SF2_et']:.3f}" + (f", SF3 {v['SF3_moy']:+.3f} ± {v['SF3_et']:.3f}" if "SF3_moy" in v else "") for k, v in rob.items()), ""]
    md += ["Entites similaires de Wang et al. generees par chaque LLM : " + "; ".join(f"{m} : {v['deux_valides']}/{v['entites']} avec deux entites valides, {v['aucune']} sans aucune" for m, v in neigh.items()), ""]
    # ---------------- 4. condition de T1 (secondaire)
    t1 = {v: {t: [float(np.nanmean(yes(M[e, j][T == t]))) for e in range(len(EX))] for t in ("C3", "C6")} for j, v in enumerate(VIEWS)}
    dom = {v: all(x >= y for x, y in zip(t1[v]["C6"], t1[v]["C3"])) for v in VIEWS}
    md += [f"Condition de chevauchement de T1 (oui(C6) >= oui(C3) pour chaque modele) : " + "; ".join(f"{v} {dom[v]} (C6 {', '.join(f'{x:.2f}' for x in t1[v]['C6'])} ; C3 {', '.join(f'{x:.2f}' for x in t1[v]['C3'])})" for v in VIEWS), ""]
    # ---------------- 5. decision
    if rep_ok and sf1 and sf2 and (sf3 or not HAS_NLI):
        dec = ("A : phenomene replique ; le calibrage contrefactuel bat les regles sans etiquette, le calibrage sans vue renommee et le verificateur NLI -> methode confirmee ; redaction."
               if HAS_NLI else "A (sous reserve) : phenomene replique, SF1 et SF2 tenus ; verificateur NLI non evalue -> le lancer avant redaction.")
    elif rep_ok and sf1 and sf2 and comb:
        dec = "A2 : SF1 et SF2 tenus ; le NLI egale ou bat M* seul, mais leur combinaison calibree bat les deux -> methode = fusion calibree contrefactuelle incluant le verificateur externe ; redaction."
    elif rep_ok and sf1 and not sf2:
        dec = "B : le calibrage avec audit bat les regles sans etiquette, mais l'apport de la vue renommee n'est pas confirme -> methode = calibrage avec sonde ; renommage presente comme instrument de mesure."
    else:
        dec = "C : aucune des configurations A, A2, B -> discussion au journal avant toute redaction."
    md += ["## 3. Decision", "", f"**{dec}**"]
    st.update(fusion={k: dict(BA=res[k][0], ic=ci(res[k][1])) for k in rules}, SF1=SF1, SF2=SF2, SF1_tenu=sf1, SF2_tenu=sf2, SF3=SF3, SF3_tenu=sf3, COMB=COMB, COMB_tenu=comb, robustesse=rob, T1=t1, T1_dominance=dom, decision=dec,
              audit=dict(n=int(len(audit)), evaluation_H5=int(PRIM.sum())), BA_lexicaux=res_lex, BA_tous=res_all, AUC_H5=aucs)
    np.savez_compressed(os.path.join(a.out, "marges_p5.npz"), M=M.astype(np.float32), NLI=NLI.astype(np.float32), NLI3=NLI3.astype(np.float32), T=T, S=S, LEX=LEX, FACT=FACT, ids=np.array(ids),
                        audit=audit, **{"score_" + k.split()[0].replace("*", "star").replace("+", "_"): v[0] for k, v in scores.items()})
    json.dump(st, open(os.path.join(a.out, "stats_p5.json"), "w"), indent=1, ensure_ascii=False, default=float)
    open(os.path.join(a.out, "report_p5.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
