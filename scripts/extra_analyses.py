"""Exploratory (post hoc) analyses reported in the manuscript, computed from the frozen P6 outputs.

Inputs  (--analysis): marges_p6_P5.npz and marges_p6_P4b.npz (first-token log-odds, labels, audit indices)
        (--src)     : the code directory (p5_analyze.py, p3_fusion.py)
        (--data)    : the cell files, as written by scripts/prepare_data.py (P5/cellsP5.jsonl, P4b/cellsB.jsonl)
Output  (--out)     : a JSON file with, for DWIE (P5) and Re-DocRED (P4b):
    percell        share of accepted items in cells C1, C3, C5 and BA on the hard set, per fusion rule   (Fig. 4a, b)
    sweep          BA as a function of the conflict rate with the preregistered audit (break-even rate)
    ensemble       BA over all 31 subsets of the five extractors                                       (Fig. 4e)
    per_relation   comparison per relation (at least 30 positive and 15 negative evaluation items)
    weights        share of the absolute calibrator weight per view over 20 audit draws
    ablation       BA of RENAME without each view and with one extractor                                (Table VIII)
    regularization BA of RENAME and Cal-SBP for C in {0.03, 0.1, 0.3, 1, 3}
    mcnemar        paired wins and losses of RENAME against MV-strict and Cal-SBP, with exact McNemar p-values
    audit          composition of the preregistered audit
    matched_sweep  BA when the audit is redrawn at the conflict rate of the evaluation (20 draws)        (Fig. 4c)
    cost           GPU-hours per view on DWIE, estimated from the throughput measured in the runs      (Table IX)

Usage: python scripts/extra_analyses.py --src src --data work/data --analysis results/analysis --out work/extra_analyses.json
"""
import argparse, collections, hashlib, itertools, json, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--data", required=True); ap.add_argument("--analysis", required=True); ap.add_argument("--out", required=True)
args = ap.parse_args()
sys.path.insert(0, args.src)
from p5_analyze import fit_logreg      # L2 logistic regression, standardized features, balanced class weights
import p3_fusion as F                  # Dawid-Skene

EX = ["Q7", "O7", "Q1.5", "Q32", "O32"]                         # order of the extractors in the npz files
VIEWS = ["strict", "base", "ren", "wang", "probe", "opin"]      # order of the views in the npz files
HARD = ["C1", "C3", "C5"]
REN, SBP, SB = ["strict", "base", "ren", "probe"], ["strict", "base", "probe"], ["strict", "base"]


def h01(s): return int(hashlib.md5(s.encode()).hexdigest(), 16) % 2


D = {}
for corpus in ["P5", "P4b"]:
    z = np.load(f"{args.analysis}/marges_p6_{corpus}.npz", allow_pickle=True)
    d = {k: z[k] for k in z.files}; d["S"] = d["S"].astype(int); d["LEX"] = d["LEX"].astype(bool)
    d["EVA"] = np.array([h01(str(f) + "|split") for f in d["FACT"]]) == 1          # evaluation half
    D[corpus] = d


def maj(Mv):
    y = np.where(np.isnan(Mv.T), -1, (Mv.T > 0).astype(int)); n = (y >= 0).sum(1); s = np.where(y >= 0, y, 0).sum(1)
    return np.where(n > 0, s / np.maximum(n, 1), -1.0) > 0.5


def feats(d, views, models=EX):
    X = np.concatenate([d["M"][EX.index(m), VIEWS.index(v)][:, None] for m in models for v in views], 1)
    return np.concatenate([np.nan_to_num(X), np.isnan(X).astype(float)], 1)


def cal(d, views, models=EX, C=0.3, idx=None):
    X = feats(d, views, models); idx = d["audit"] if idx is None else idx
    return fit_logreg(X[idx], d["S"][idx], C=C)(X)


def votes01(d, es, j): return np.where(np.isnan(d["M"][es, j].T), -1, (d["M"][es, j].T > 0).astype(int))


def rules(d, models=EX):
    M = d["M"]; es = [EX.index(m) for m in models]; r = {}
    r["MV-strict"] = maj(M[es, 0]); r["MV-base"] = maj(M[es, 1]); r["MV-renamed"] = maj(M[es, 2])
    r["Dawid-Skene"] = F.dawid_skene(np.concatenate([votes01(d, es, j) for j in (0, 1)], 1)) > 0.5
    r["CAD"] = maj(2 * M[es, 0] - M[es, 4]); r["Opinion"] = maj(M[es, 5])
    r["Cal-SB"] = cal(d, SB, models) > 0.5; r["Cal-SBP"] = cal(d, SBP, models) > 0.5; r["RENAME"] = cal(d, REN, models) > 0.5
    return {k: v & d["LEX"] for k, v in r.items()}


def ba_sel(d, acc, sel):
    S = d["S"]; return 0.5 * (acc[sel & (S == 1)].mean() + 1 - acc[sel & (S == 0)].mean())


def ba_rho(d, acc, rho):
    T, EVA = d["T"], d["EVA"]
    return 0.5 * (rho * acc[EVA & (T == "C3")].mean() + (1 - rho) * acc[EVA & (T == "C1")].mean()) + 0.5 * (1 - acc[EVA & (T == "C5")].mean())


def r3(x): return round(float(x), 3)


OUT = {}
for corpus in ["P5", "P4b"]:
    d = D[corpus]; T, EVA, S = d["T"], d["EVA"], d["S"]; sel = EVA & np.isin(T, HARD); o = OUT[corpus] = {}
    fixed = rules(d)
    # ---- acceptance per cell
    o["percell"] = t = {k: dict(C1=r3(a[EVA & (T == "C1")].mean()), C3=r3(a[EVA & (T == "C3")].mean()), C5=r3(a[EVA & (T == "C5")].mean()),
                              BA=r3(ba_sel(d, a, sel))) for k, a in fixed.items()}
    # ---- conflict-rate sweep with the preregistered audit (from the rounded per-cell rates, as reported)
    f = lambda k, rho: 0.5 * (rho * t[k]["C3"] + (1 - rho) * t[k]["C1"]) + 0.5 * (1 - t[k]["C5"])
    others = [k for k in t if k != "RENAME"]; grid = np.linspace(0, 1, 1001)
    best = np.array([max(f(k, r) for k in others) for r in grid]); ren = np.array([f("RENAME", r) for r in grid])
    o["sweep"] = {"break_even": float(grid[np.argmax(ren >= best)]), "at0": (r3(ren[0]), r3(best[0]), max(others, key=lambda k: f(k, 0))),
                  "at0.1": (r3(ren[100]), r3(best[100])), "at0.5": (r3(ren[500]), r3(best[500])), "at1": (r3(ren[1000]), r3(best[1000]), max(others, key=lambda k: f(k, 1)))}
    # ---- all subsets of the extractors
    res = {}
    for k in range(1, 6):
        vals = collections.defaultdict(list)
        for sub in map(list, itertools.combinations(EX, k)):
            es = [EX.index(m) for m in sub]
            vals["RENAME"].append(ba_sel(d, (cal(d, REN, sub) > 0.5) & d["LEX"], sel)); vals["Cal-SBP"].append(ba_sel(d, (cal(d, SBP, sub) > 0.5) & d["LEX"], sel))
            ds = F.dawid_skene(np.concatenate([votes01(d, es, j) for j in (0, 1)], 1)) > 0.5
            vals["Dawid-Skene"].append(ba_sel(d, ds & d["LEX"], sel)); vals["MV-strict"].append(ba_sel(d, maj(d["M"][es, 0]) & d["LEX"], sel))
        res[k] = {r: (r3(np.mean(vals[r])), r3(np.min(vals[r])), r3(np.max(vals[r]))) for r in ["RENAME", "Cal-SBP", "Dawid-Skene", "MV-strict"]}
        res[k]["wins"] = (int(sum(a > b for a, b in zip(vals["RENAME"], vals["Cal-SBP"]))), len(vals["RENAME"]))
    o["ensemble"] = res
    # ---- per relation
    cellf = f"{args.data}/P5/cellsP5.jsonl" if corpus == "P5" else f"{args.data}/P4b/cellsB.jsonl"; rel = {}
    for line in open(cellf):
        c = json.loads(line)
        if c.get("view") == "strict": rel[c.get("orig", c["id"])] = c["rel_name"]
    RELS = np.array([rel.get(str(i), "?") for i in d["ids"]]); rows = []
    for rn in sorted(set(RELS)):
        s = sel & (RELS == rn)
        if (s & (S == 1)).sum() >= 30 and (s & (S == 0)).sum() >= 15: rows.append({k: ba_sel(d, fixed[k], s) for k in ["RENAME", "Cal-SBP", "Dawid-Skene", "MV-strict"]})
    o["per_relation"] = {"n_rel": len(rows), "wins_vs_CalSBP": int(sum(b["RENAME"] > b["Cal-SBP"] for b in rows)), "wins_vs_DS": int(sum(b["RENAME"] > b["Dawid-Skene"] for b in rows)),
                         "wins_vs_MV": int(sum(b["RENAME"] > b["MV-strict"] for b in rows)), "median_gain_vs_CalSBP": r3(np.median([b["RENAME"] - b["Cal-SBP"] for b in rows])),
                         "median_gain_vs_MV": r3(np.median([b["RENAME"] - b["MV-strict"] for b in rows]))}
    # ---- calibrator weights over 20 audit draws (draw 0 is the preregistered audit)
    def fit_w(X, y, C=0.3, iters=100):
        mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1
        Z = np.c_[np.ones(len(X)), (X - mu) / sd]; w = np.zeros(Z.shape[1]); n = len(y)
        cw = np.where(y == 1, n / (2 * max(y.sum(), 1)), n / (2 * max((1 - y).sum(), 1))); lam = np.r_[0, np.full(Z.shape[1] - 1, 1 / C)]
        for _ in range(iters):
            p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30))); g = Z.T @ (cw * (p - y)) + lam * w
            H = (Z * (cw * p * (1 - p))[:, None]).T @ Z + np.diag(lam) + 1e-8 * np.eye(len(w)); step = np.linalg.solve(H, g); w -= step
            if np.abs(step).max() < 1e-8: break
        return w
    pool = np.where(~EVA & np.isin(T, HARD))[0]; X = feats(d, REN); W = []
    for seed in range(20):
        idx = d["audit"] if seed == 0 else np.random.default_rng(500 + seed).choice(pool, 200, replace=False)
        W.append(fit_w(X[idx], S[idx])[1:21].reshape(5, 4))
    W = np.array(W); share = np.abs(W).sum(1) / np.abs(W).sum((1, 2))[:, None]
    o["weights"] = {"share_mean": dict(zip(REN, np.round(share.mean(0), 3).tolist())), "share_sd": dict(zip(REN, np.round(share.std(0), 3).tolist())),
                    "sum_by_view_mean": dict(zip(REN, np.round(W.mean(0).sum(0), 3).tolist())),
                    "frac_draws_probe_sum_negative": float((W[:, :, 3].sum(1) < 0).mean()), "frac_draws_ren_largest": float((share.argmax(1) == 2).mean())}
    # ---- ablations (Table VIII): views of all five extractors, and RENAME with one extractor, with and without the renamed view
    def ba_views(vs, models=EX): return round(float(ba_sel(d, (cal(d, vs, models) > 0.5) & d["LEX"], sel)), 4)
    ab = {"RENAME": ba_views(REN), "-renamed (Cal-SBP)": ba_views(SBP), "-probe": ba_views(["strict", "base", "ren"]), "-base": ba_views(["strict", "ren", "probe"]),
          "-strict": ba_views(["base", "ren", "probe"]), "renamed + probe": ba_views(["ren", "probe"]), "renamed only": ba_views(["ren"]),
          "+opinion": ba_views(REN + ["opin"])}
    for m in EX: ab["single " + m] = ba_views(REN, [m]); ab["single " + m + " -renamed"] = ba_views(SBP, [m])
    o["ablation"] = ab
    # ---- regularization, McNemar, audit composition
    o["regularization"] = {str(C): (r3(ba_sel(d, (cal(d, REN, C=C) > 0.5) & d["LEX"], sel)), r3(ba_sel(d, (cal(d, SBP, C=C) > 0.5) & d["LEX"], sel))) for C in [0.03, 0.1, 0.3, 1.0, 3.0]}
    from scipy.stats import binomtest
    mc = {}; ok_r = fixed["RENAME"] == S.astype(bool)
    for name in ["MV-strict", "Cal-SBP"]:
        ok_o = fixed[name] == S.astype(bool); row = {}
        for typ in HARD + ["H"]:
            s = sel if typ == "H" else EVA & (T == typ); b = int((s & ok_r & ~ok_o).sum()); c = int((s & ~ok_r & ok_o).sum()); row[typ] = (b, c)
        row["p"] = float(binomtest(min(row["H"]), sum(row["H"]), 0.5).pvalue); mc[name] = row
    o["mcnemar"] = mc
    o["audit"] = {t_: int((T[d["audit"]] == t_).sum()) for t_ in HARD}; o["audit"]["n_hard_eval"] = int(sel.sum())

# ---- conflict rate with the audit redrawn at the same rate (133 positives with a share rho of C3, 67 C5 negatives; 20 draws)
OUT["matched_sweep"] = {}
for corpus in ["P5", "P4b"]:
    d = D[corpus]; T, EVA, LEX = d["T"], d["EVA"], d["LEX"]; pool = {t: np.where(~EVA & (T == t))[0] for t in HARD}; fixed = rules(d); res = {}
    for rho in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]:
        r = {k: [] for k in ["RENAME", "Cal-SBP", "Cal-SB"]}
        for seed in range(20):
            rng = np.random.default_rng(1000 + seed); n3 = int(round(rho * 133)); n1 = 133 - n3
            idx = np.concatenate([rng.choice(pool["C1"], n1, replace=False), rng.choice(pool["C3"], n3, replace=False), rng.choice(pool["C5"], 67, replace=False)])
            for name, vs in (("RENAME", REN), ("Cal-SBP", SBP), ("Cal-SB", SB)): r[name].append(ba_rho(d, (cal(d, vs, idx=idx) > 0.5) & LEX, rho))
        row = {k: (r3(np.mean(v)), r3(np.std(v))) for k, v in r.items()}
        for k in ["MV-strict", "MV-base", "Dawid-Skene", "CAD", "MV-renamed"]: row[k] = r3(ba_rho(d, fixed[k], rho))
        bestcal = np.maximum(r["Cal-SBP"], r["Cal-SB"])
        row["gain_vs_bestcal"] = r3(np.mean(np.array(r["RENAME"]) - bestcal)); row["wins_vs_bestcal"] = int(np.sum(np.array(r["RENAME"]) > bestcal)); res[str(rho)] = row
    OUT["matched_sweep"][corpus] = res

# ---- inference cost on DWIE: tokens per prompt and throughput (tokens per second on one NVIDIA A800 GPU) read from the run logs
TOKENS_32B = {"Q32": 75085361, "O32": 74333898}        # total prompt tokens of the P6 run on DWIE (5 document views + probes)
N_ITEMS, N_PROBES, PROBE_TOKENS = 15424, 8693, 50
THROUGHPUT = {"Q1.5": 42907, "Q7": 12833, "O7": 10432, "Q32": 3002, "O32": 2875}
per_prompt = {m: (TOKENS_32B[m] - N_PROBES * PROBE_TOKENS) / (5 * N_ITEMS) for m in TOKENS_32B}
view_h = {m: N_ITEMS * per_prompt["Q32" if m.startswith("Q") else "O32"] / THROUGHPUT[m] / 3600 for m in THROUGHPUT}
OUT["cost"] = {"tokens_per_document_prompt": {m: round(v) for m, v in per_prompt.items()}, "gpu_hours_per_view": {m: round(v, 2) for m, v in view_h.items()},
               "five_extractors": {"one_view": round(sum(view_h.values()), 1), "two_views": round(2 * sum(view_h.values()), 1), "three_views": round(3 * sum(view_h.values()), 1)},
               "single_extractor_three_views": {m: round(3 * v, 2) for m, v in view_h.items()}}
json.dump(OUT, open(args.out, "w"), indent=1, default=str)
print("written", args.out)
