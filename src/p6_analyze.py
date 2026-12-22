#!/usr/bin/env python3
"""P6 : analyse pre-enregistree (preregistration-P6-2026-12-20.md). numpy seul.

Cinq extracteurs (Q7, O7, Q1.5 deja mesures en P4-b/P5 ; Q32, O32 nouveaux), vues strict, base, ren, wang (P5), sonde, opinion ;
deux corpus (P5 = DWIE, principal ; P4b = Re-DocRED neuf, replication). Methode et critere de P5 (journal D79) : calibreurs sur
l'audit seul (200 items C1, C3, C5 de la moitie calibration), critere principal = BA sur H5 (C1, C3 contre C5).
Nouvelles references : CAD (Shi et al., NAACL 2024 ; alpha = 1, valeur des auteurs pour les conflits de connaissances), AdaCAD
(alpha = divergence de Jensen-Shannon entre les distributions oui/non avec et sans document), invite d'opinion (Zhou et al., 2023).
Usage : p6_analyze.py --data DIR --res6 DIR --res5 DIR --res4b DIR --out DIR [--boot 2000] [--smoke]"""
import argparse, json, os, collections
import numpy as np
import p3_fusion as F
from p5_analyze import fit_logreg, h01

EX = ["Q7", "O7", "Q1.5", "Q32", "O32"]
SMALL, LARGE = ["Q7", "O7", "Q1.5"], ["Q32", "O32"]
VIEWS = ["strict", "base", "ren", "wang", "probe", "opin"]          # index 4 = sonde (comme P4-b/P5)
TYPES = ["C1", "C2", "C3", "C4", "C5", "C6"]
THR = dict(SF1=0.02, SF2=0.01, SF3=0.0, COMB=0.0, HL=0.05, HS=0.10, INV_S=0.03, INV_L=0.05, INV_R=0.10)
N_AUDIT, SEED, CAD_ALPHA = 200, 20261223, 1.0
CORP = {"P5": ("cellsP5.jsonl", "votesP5_{m}.jsonl"), "P4b": ("cellsB.jsonl", "votesB_{m}.jsonl")}


def load_votes(path):
    return {r["id"]: r["ly"] - r["ln"] for r in map(json.loads, open(path))} if os.path.exists(path) else {}


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def jsd2(p, q):
    """Divergence de Jensen-Shannon (base 2) entre deux lois de Bernoulli."""
    def h(x):
        x = np.clip(x, 1e-12, 1 - 1e-12); return -(x * np.log2(x) + (1 - x) * np.log2(1 - x))
    return h((p + q) / 2) - (h(p) + h(q)) / 2


def analyse(corpus, a, md, st_all):
    cf, vf = CORP[corpus]
    res_old = a.res5 if corpus == "P5" else a.res4b
    cells = [json.loads(l) for l in open(os.path.join(a.data, corpus, cf))]
    marg = {}
    for m in EX:
        new = load_votes(os.path.join(a.res6, f"votesP6_{corpus}_{m}.jsonl"))
        old = load_votes(os.path.join(res_old, vf.format(m=m))) if m in SMALL else {}
        old.update(new); marg[m] = old
    nli = {}
    p = os.path.join(res_old, "nli.jsonl")
    if os.path.exists(p):
        for r in map(json.loads, open(p)):
            nli[r["id"]] = (r["c"], r["n"], r["e"])
    items = collections.OrderedDict()
    for c in cells:
        if c["corpus"] != "R" or c["view"] in ("probe", "nli") or c.get("kind") != "vote":
            continue
        it = items.setdefault(c["orig"], dict(fact=c["fact"], type=c["type"], S=c["S"], lex=c["lex"], set=c["set"], probe=c["probe_id"], doc=c["doc"]))
        if c["view"] == "strict":
            it["trip"] = (c["head"], c["rel_name"], c["tail"])
    ids = list(items); N = len(ids)
    T = np.array([items[i]["type"] for i in ids]); S = np.array([items[i]["S"] for i in ids]); LEX = np.array([items[i]["lex"] for i in ids]).astype(bool)
    FACT = np.array([items[i]["fact"] for i in ids]); DOC = np.array([items[i]["doc"] for i in ids])
    TRIP = ["|".join(items[i].get("trip", ("", "", ""))) for i in ids]
    M = np.full((len(EX), len(VIEWS), N), np.nan)
    for e, m in enumerate(EX):
        for k, i in enumerate(ids):
            for j, v in enumerate(VIEWS):
                M[e, j, k] = marg[m].get(items[i]["probe"], np.nan) if v == "probe" else marg[m].get(f"{i}_{v}", np.nan)
    if corpus == "P4b":
        M[:, 3, :] = np.nan                    # vue Wang de P4-b (voisins du corpus) : hors analyse P6 (version non fidele)
    NLI3 = np.array([nli.get(f"{i}_nli", (np.nan,) * 3) for i in ids], float).reshape(N, 3)
    NLI = NLI3[:, 2] - NLI3[:, :2].max(1)
    used_views = [v for v in VIEWS if not (corpus == "P4b" and v == "wang")]
    cov = {f"{m}_{v}": float(np.mean(~np.isnan(M[e, VIEWS.index(v)]))) for e, m in enumerate(EX) for v in used_views}
    st = dict(n_items=int(N), types={str(k): int(v) for k, v in collections.Counter(T).items()}, couverture=cov, couverture_nli=float(np.mean(~np.isnan(NLI))))
    mincov = min(cov.values())
    md += [f"# Corpus {corpus}", "", f"Items : {N} {st['types']}. Couverture minimale (modele x vue) : {mincov:.4f} ; NLI : {st['couverture_nli']:.4f}"
           + (" -- ATTENTION : votes manquants." if mincov < 0.999 else "."), ""]
    uf = {f: k for k, f in enumerate(sorted(set(FACT)))}; fi = np.array([uf[f] for f in FACT])
    W = np.random.default_rng(SEED).multinomial(len(uf), np.ones(len(uf)) / len(uf), size=a.boot).astype(np.float32)
    def rate_b(x, sel):
        sel = sel & ~np.isnan(x)
        s = np.bincount(fi[sel], weights=x[sel], minlength=len(uf)); n = np.bincount(fi[sel], minlength=len(uf)).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return s.sum() / max(n.sum(), 1), (W @ s) / (W @ n)
    def ci(b):
        b = np.asarray(b, float); b = b[np.isfinite(b)]
        return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))) if len(b) else (float("nan"), float("nan"))
    yes = lambda x: np.where(np.isnan(x), np.nan, (x > 0).astype(float))
    # ---------------- 1. phenomene et invariance (5 modeles)
    md += ["## 1. Phenomene et invariance par renommage", "", "| Modele | Vue | " + " | ".join(TYPES) + " | suppression C1-C3 [IC] | blanchiment C4-C2 [IC] |",
           "|---|---|" + "---|" * len(TYPES) + "---|---|"]
    rep = {}
    for e, m in enumerate(EX):
        rep[m] = {}
        for v in ("strict", "ren", "opin"):
            y = yes(M[e, VIEWS.index(v)])
            r = {t: rate_b(y, T == t) for t in TYPES}
            sup = (r["C1"][0] - r["C3"][0], r["C1"][1] - r["C3"][1]); lau = (r["C4"][0] - r["C2"][0], r["C4"][1] - r["C2"][1])
            rep[m][v] = dict(taux={t: float(r[t][0]) for t in TYPES}, suppression=float(sup[0]), suppression_ic=ci(sup[1]), blanchiment=float(lau[0]), blanchiment_ic=ci(lau[1]))
            md.append(f"| {m} | {v} | " + " | ".join(f"{r[t][0]:.3f}" for t in TYPES) + f" | {sup[0]:+.3f} [{ci(sup[1])[0]:+.3f}, {ci(sup[1])[1]:+.3f}] | {lau[0]:+.3f} [{ci(lau[1])[0]:+.3f}, {ci(lau[1])[1]:+.3f}] |")
    HL = {m: bool(rep[m]["strict"]["blanchiment"] >= THR["HL"] and rep[m]["strict"]["blanchiment_ic"][0] > 0) for m in EX}
    HS = {m: bool(rep[m]["strict"]["suppression"] >= THR["HS"] and rep[m]["strict"]["suppression_ic"][0] > 0) for m in EX}
    INV = {m: bool(abs(rep[m]["ren"]["suppression"]) <= THR["INV_S"] and rep[m]["ren"]["blanchiment"] <= THR["INV_L"]
                   and rep[m]["ren"]["blanchiment"] <= THR["INV_R"] * max(rep[m]["strict"]["blanchiment"], 0)) for m in EX}
    scale = bool(all(HL[m] and HS[m] for m in LARGE))
    pr = M[:, 4, :]
    dose = {}
    for e, m in enumerate(EX):
        s4 = (T == "C4") & ~np.isnan(pr[e])
        if s4.sum() < 50:
            continue
        q = np.quantile(pr[e][s4], [0.2, 0.4, 0.6, 0.8]); g = np.digitize(pr[e][s4], q)
        dose[m] = dict(strict=[float(np.nanmean(yes(M[e, 0][s4])[g == k])) for k in range(5)], ren=[float(np.nanmean(yes(M[e, 2][s4])[g == k])) for k in range(5)])
    md += ["", "Dose-reponse, oui(C4) par quintile de croyance (sonde) : " + "; ".join(f"{m} strict {' '.join(f'{x:.2f}' for x in d['strict'])} | renomme {' '.join(f'{x:.2f}' for x in d['ren'])}" for m, d in dose.items()), "",
           f"HL : {HL} ; HS : {HS} ; invariance : {INV}.", f"**Phenomene a l'echelle 32B (HL et HS pour Q32 et O32) : {scale}.**", ""]
    # ---------------- 2. fusion (5 modeles ; audit seul)
    half = np.array([h01(f + "|split") for f in FACT]); CAL, EVA = half == 0, half == 1
    H5 = np.isin(T, ["C1", "C3", "C5"])
    cand = np.where(CAL & H5)[0]
    audit = np.random.default_rng(SEED).choice(cand, min(N_AUDIT, len(cand)), replace=False)
    def feats(js, probe=True, nli=False, models=None):
        es = [EX.index(m) for m in (models or EX)]
        X = np.concatenate([M[es, j].T for j in js] + ([M[es, 4].T] if probe else []) + ([NLI3] if nli else []), 1); miss = np.isnan(X)
        return np.concatenate([np.nan_to_num(X), miss.astype(float)], 1)
    def cal_sc(js, probe=True, nli=False, idx=None, models=None):
        X = feats(js, probe, nli, models); t = audit if idx is None else idx; return fit_logreg(X[t], S[t])(X)
    def maj_from(Mv):                                                   # Mv : (E, N) marges ; vote majoritaire strict
        y = np.where(np.isnan(Mv.T), -1, (Mv.T > 0).astype(int)); n = (y >= 0).sum(1); s = np.where(y >= 0, y, 0).sum(1)
        return np.where(n > 0, s / np.maximum(n, 1), -1.0)
    def cad(es, alpha=None):
        c, nc = M[es, 0], M[es, 4]
        al = CAD_ALPHA if alpha is None else jsd2(sig(c), sig(nc))
        return (1 + al) * c - al * nc
    def rules_for(models):
        es = [EX.index(m) for m in models]
        sc = {}
        sc["M* calibrage contrefactuel (strict, base, sonde, renomme)"] = (cal_sc([0, 1, 2], models=models), 0.5)
        sc["B1 vote majoritaire strict"] = (maj_from(M[es, 0]), 0.5 + 1e-9)
        sc["B2 vote majoritaire base"] = (maj_from(M[es, 1]), 0.5 + 1e-9)
        sc["B3 Dawid-Skene strict+base"] = (F.dawid_skene(np.concatenate([np.where(np.isnan(M[es, j].T), -1, (M[es, j].T > 0).astype(int)) for j in (0, 1)], 1)), 0.5)
        if corpus == "P5":
            sc["B4 intervention de Wang et al. (majorite)"] = (maj_from(M[es, 3]), 0.5 + 1e-9)
        sc["B6 vote majoritaire renomme"] = (maj_from(M[es, 2]), 0.5 + 1e-9)
        sc["B10 CAD alpha=1 (majorite)"] = (maj_from(cad(es)), 0.5 + 1e-9)
        sc["B11 AdaCAD (majorite)"] = (maj_from(cad(es, alpha="jsd")), 0.5 + 1e-9)
        sc["B12 invite d'opinion (majorite)"] = (maj_from(M[es, 5]), 0.5 + 1e-9)
        if not np.isnan(NLI).all():
            sc["B5 NLI DeBERTa-large-MNLI"] = (np.nan_to_num(NLI, nan=-50.0), 0.0)
        sc["B7 calibrage strict+base (meme audit)"] = (cal_sc([0, 1], probe=False, models=models), 0.5)
        sc["B8 calibrage strict+base+sonde (meme audit)"] = (cal_sc([0, 1], models=models), 0.5)
        sc["B13 calibrage strict+base+sonde+opinion (meme audit)"] = (cal_sc([0, 1, 5], models=models), 0.5)
        if not np.isnan(NLI).all():
            sc["B9 NLI calibre (meme audit)"] = (cal_sc([], probe=False, nli=True, models=models), 0.5)
            sc["M*+NLI calibrage contrefactuel + NLI (secondaire)"] = (cal_sc([0, 1, 2], nli=True, models=models), 0.5)
        return sc
    def ba_on(acc, sel):
        e1, b1 = rate_b(acc.astype(float), sel & (S == 1)); e0, b0 = rate_b(1 - acc.astype(float), sel & (S == 0))
        return 0.5 * (e1 + e0), 0.5 * (b1 + b0)
    def auc(sc, sel):
        y = S[sel]; x = sc[sel]; o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1)
        for v in np.unique(x):
            w = x == v
            if w.sum() > 1:
                r[w] = r[w].mean()
        n1 = y.sum(); n0 = len(y) - n1
        return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))
    PRIM = EVA & H5; NAT = EVA & np.isin(T, ["C1", "C5"])
    key = "M* calibrage contrefactuel (strict, base, sonde, renomme)"
    def evaluate(models, label, write_table=True):
        scores = rules_for(models)
        rules = {k: (sc > th) & LEX for k, (sc, th) in scores.items()}
        res = {k: ba_on(v, PRIM) for k, v in rules.items()}
        res_nat = {k: ba_on(v, NAT)[0] for k, v in rules.items()}
        aucs = {k: auc(np.where(LEX, sc, -1e9), PRIM) for k, (sc, th) in scores.items()}
        if write_table:
            md.extend([f"### Fusion : {label}", "", "| Regle | BA H5 [IC] (principal) | BA naturels C1/C5 | AUC H5 | " + " | ".join(TYPES) + " |", "|---|---|---|---|" + "---|" * len(TYPES)])
            for k, v in rules.items():
                e_, b = res[k]; c = ci(b)
                md.append(f"| {k} | {e_:.3f} [{c[0]:.3f}, {c[1]:.3f}] | {res_nat[k]:.3f} | {aucs[k]:.3f} | " + " | ".join(f"{v[EVA & (T == t)].mean():.3f}" for t in TYPES) + " |")
        free = [k for k in rules if k.split()[0] in ("B1", "B2", "B3", "B4", "B6", "B10", "B11", "B12")]
        cal = [k for k in rules if k.split()[0] in ("B7", "B8", "B13")]
        ext = [k for k in rules if k.split()[0] in ("B5", "B9")]
        def cmp(a_, b_, thr):
            d = dict(contre=b_, est=float(res[a_][0] - res[b_][0]), ic=ci(res[a_][1] - res[b_][1])); return d, bool(d["est"] >= thr and d["ic"][0] > 0)
        bf = max(free, key=lambda k: res[k][0]); bc = max(cal, key=lambda k: res[k][0])
        out = dict(BA={k: float(v[0]) for k, v in res.items()}, BA_naturels=res_nat, AUC=aucs)
        out["SF1"], out["SF1_tenu"] = cmp(key, bf, THR["SF1"]); out["SF2"], out["SF2_tenu"] = cmp(key, bc, THR["SF2"])
        out["SF3"] = out["SF3_tenu"] = out["COMB"] = out["COMB_tenu"] = None
        if ext:
            be = max(ext, key=lambda k: res[k][0]); out["SF3"], out["SF3_tenu"] = cmp(key, be, THR["SF3"])
            kc = "M*+NLI calibrage contrefactuel + NLI (secondaire)"; ref = max([key, be], key=lambda k: res[k][0])
            out["COMB"], out["COMB_tenu"] = cmp(kc, ref, THR["COMB"])
        fmt = lambda d, ok, thr: f"{d['est']:+.3f} [{d['ic'][0]:+.3f}, {d['ic'][1]:+.3f}] -> {'TENU' if ok else 'NON TENU'} (seuil {thr})"
        if write_table:
            md.extend(["", f"**SF1** (contre {out['SF1']['contre']}) : " + fmt(out["SF1"], out["SF1_tenu"], THR["SF1"]) + ".",
                       f"**SF2** (contre {out['SF2']['contre']}) : " + fmt(out["SF2"], out["SF2_tenu"], THR["SF2"]) + "."]
                      + ([f"**SF3** (contre {out['SF3']['contre']}) : " + fmt(out["SF3"], out["SF3_tenu"], THR["SF3"]) + ".",
                          f"COMB (secondaire, contre {out['COMB']['contre']}) : " + fmt(out["COMB"], out["COMB_tenu"], THR["COMB"]) + "."] if ext else ["SF3 : non evalue (NLI absent)."]) + [""])
        return out, rules, scores
    md += ["## 2. Fusion (moitie evaluation ; filtre lexical pour toutes les regles ; calibreurs sur l'audit seul)", "",
           f"Audit : {len(audit)} items (C1, C3, C5 de la moitie calibration). Critere principal : BA sur H5 = {int(PRIM.sum())} items.", ""]
    main_out, rules5, scores5 = evaluate(EX, "cinq extracteurs (principal)")
    large_out, _, _ = evaluate(LARGE, "extracteurs de 32B seuls (secondaire)")
    # ---------------- 3. secondaires
    # (a) base de faits construite de bout en bout : un triplet (tete, relation, queue) entre dans la base s'il est accepte dans au moins
    #     un document de la moitie evaluation ; or : triplet exprime dans au moins un de ses documents. Deux corpus : naturel (C1, C5)
    #     et mis a jour (C3 : documents dont la valeur contredit la memoire ; C5)
    def kb(rule, types):
        acc, gold = collections.defaultdict(bool), collections.defaultdict(bool)
        for k in np.where(EVA & np.isin(T, types))[0]:
            acc[TRIP[k]] |= bool(rule[k]); gold[TRIP[k]] |= bool(S[k] == 1)
        tp = sum(acc[t] and gold[t] for t in acc); fp = sum(acc[t] and not gold[t] for t in acc); fn = sum((not acc[t]) and gold[t] for t in acc)
        p_ = tp / max(tp + fp, 1); r_ = tp / max(tp + fn, 1); return p_, r_, 2 * p_ * r_ / max(p_ + r_, 1e-9)
    upd = {k: dict(naturel=kb(r, ["C1", "C5"]), mis_a_jour=kb(r, ["C3", "C5"])) for k, r in rules5.items()}
    md += ["## 3. Analyses secondaires", "", "(a) Base de faits construite de bout en bout (moitie evaluation, cinq extracteurs ; precision / rappel / F1 au niveau des triplets) :", "",
           "| Regle | corpus naturel P / R / F1 | corpus mis a jour P / R / F1 |", "|---|---|---|"]
    md += [f"| {k} | {v['naturel'][0]:.3f} / {v['naturel'][1]:.3f} / {v['naturel'][2]:.3f} | {v['mis_a_jour'][0]:.3f} / {v['mis_a_jour'][1]:.3f} / {v['mis_a_jour'][2]:.3f} |" for k, v in upd.items()] + [""]
    # (b) robustesse : 20 tirages d'audit par taille
    bah = lambda acc: 0.5 * (acc[PRIM & (S == 1)].mean() + (1 - acc[PRIM & (S == 0)]).mean())
    free_best = max(bah(v) for k, v in rules5.items() if k.split()[0] in ("B1", "B2", "B3", "B4", "B6", "B10", "B11", "B12"))
    rob = {}
    for n_a in (50, 100, 200, 500):
        d1, d2 = [], []
        for r in range(5 if a.smoke else 20):
            au = np.random.default_rng(1000 + r).choice(cand, min(n_a, len(cand)), replace=False)
            cb = lambda js, probe=True: (cal_sc(js, probe, idx=au) > 0.5) & LEX
            mm = bah(cb([0, 1, 2])); d1.append(mm - free_best); d2.append(mm - max(bah(cb([0, 1], False)), bah(cb([0, 1])), bah(cb([0, 1, 5]))))
        rob[n_a] = dict(SF1_moy=float(np.mean(d1)), SF1_et=float(np.std(d1)), SF1_min=float(np.min(d1)), SF2_moy=float(np.mean(d2)), SF2_et=float(np.std(d2)))
    md += ["(b) Robustesse (20 tirages d'audit, H5) : " + "; ".join(f"n={k} : SF1 {v['SF1_moy']:+.3f} ± {v['SF1_et']:.3f} (min {v['SF1_min']:+.3f}), SF2 {v['SF2_moy']:+.3f} ± {v['SF2_et']:.3f}" for k, v in rob.items()), ""]
    # (c) partage par document (10 partages)
    ds1, ds2 = [], []
    for r in range(3 if a.smoke else 10):
        hd = np.array([h01(f"{x}|docsplit{r}") for x in DOC]); CALd, EVAd = hd == 0, hd == 1
        au = np.random.default_rng(r).choice(np.where(CALd & H5)[0], N_AUDIT, replace=False)
        sel = EVAd & H5
        bd = lambda acc: 0.5 * (acc[sel & (S == 1)].mean() + (1 - acc[sel & (S == 0)]).mean())
        cb = lambda js, probe=True: (cal_sc(js, probe, idx=au) > 0.5) & LEX
        mm = bd(cb([0, 1, 2]))
        ds1.append(mm - max(bd(v) for k, v in rules5.items() if k.split()[0] in ("B1", "B2", "B3", "B4", "B6", "B10", "B11", "B12")))
        ds2.append(mm - max(bd(cb([0, 1], False)), bd(cb([0, 1])), bd(cb([0, 1, 5]))))
    md += [f"(c) Partage par document ({len(ds1)} partages) : M* - meilleure regle sans etiquette {np.mean(ds1):+.3f} ± {np.std(ds1):.3f} (min {np.min(ds1):+.3f}) ; M* - meilleur calibrage sans renommage {np.mean(ds2):+.3f} ± {np.std(ds2):.3f} (min {np.min(ds2):+.3f}).", ""]
    st.update(phenomene=rep, HL=HL, HS=HS, invariance=INV, phenomene_32B=scale, dose=dose, fusion_5=main_out, fusion_32B=large_out,
              base_de_faits=upd, robustesse=rob, partage_document=dict(SF1=[float(x) for x in ds1], SF2=[float(x) for x in ds2]), audit=dict(n=int(len(audit)), H5_eval=int(PRIM.sum())))
    st_all[corpus] = st
    np.savez_compressed(os.path.join(a.out, f"marges_p6_{corpus}.npz"), M=M.astype(np.float32), NLI3=NLI3.astype(np.float32), T=T, S=S, LEX=LEX, FACT=FACT, DOC=DOC, ids=np.array(ids), audit=audit)
    return main_out, scale


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "res6", "res5", "res4b", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    md, st = ["# P6 : passage a l'echelle (32B) et references de fidelite au contexte", ""], dict(seuils=THR, cad_alpha=CAD_ALPHA)
    o5, sc5 = analyse("P5", a, md, st)
    o4, sc4 = analyse("P4b", a, md, st)
    ok5 = bool(o5["SF1_tenu"] and o5["SF2_tenu"] and (o5["SF3_tenu"] or o5["SF3"] is None))
    if ok5:
        dec = "A : sur P5 (principal), avec cinq extracteurs dont deux de 32B, M* bat les regles sans etiquette (CAD, AdaCAD et opinion compris), le calibrage sans vue renommee et le NLI."
    elif o5["SF1_tenu"] and o5["SF2_tenu"] and o5["COMB_tenu"]:
        dec = "A2 : SF1 et SF2 tenus sur P5 ; le NLI egale ou bat M*, mais leur combinaison bat les deux."
    elif o5["SF1_tenu"]:
        dec = "B : SF1 tenu sur P5, SF2 non tenu : l'apport de la vue renommee ne se confirme pas avec les extracteurs de 32B."
    else:
        dec = "C : SF1 non tenu sur P5 -> discussion au journal avant toute redaction."
    rep4 = f"Replication sur P4-b (secondaire) : SF1 {'tenu' if o4['SF1_tenu'] else 'non tenu'}, SF2 {'tenu' if o4['SF2_tenu'] else 'non tenu'}, SF3 {'tenu' if o4['SF3_tenu'] else ('non tenu' if o4['SF3'] is not None else 'non evalue')}."
    md += ["# Decision", "", f"**{dec}**", "", rep4, f"Phenomene a l'echelle 32B : P5 {sc5}, P4-b {sc4}.", ""]
    st.update(decision=dec, replication_P4b=rep4)
    json.dump(st, open(os.path.join(a.out, "stats_p6.json"), "w"), indent=1, ensure_ascii=False, default=float)
    open(os.path.join(a.out, "report_p6.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
