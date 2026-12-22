"""P3 : fusion « lecture contre memoire » (modele croise a classes latentes) et methodes de reference.

Donnees d'entree : pour chaque item i (une valeur candidate (h, r, v) lue dans un contexte documentaire) et chaque
extracteur e, des votes binaires dans plusieurs vues :
  vues « doc »    : vote avec le document (une ou plusieurs invites) -> dependent de S et de M_e
  vue  « mask »   : vote sur le document dont le sujet est masque    -> depend de S et (fuite eventuelle) de M_e
  vue  « probe »  : vote sans document                               -> depend de M_e seulement
Une valeur manquante est codee -1 (marginalisee dans la vraisemblance).

Modele : classe latente c = (S, M_1, ..., M_E), S = le document enonce v, M_e = l'extracteur e croit v.
  P(x_{i,e,v} = 1 | c) = theta[e, v, S, M_e]  pour une vue documentaire ou masquee ;
  P(x_{i,e,v} = 1 | c) = theta[e, v, 0, M_e]  pour la sonde (independante de S par construction).
Les votes sont independants sachant la classe (hypothese declaree). Estimation par EM, plusieurs departs,
meilleure vraisemblance retenue ; a priori Beta(1+a, 1+a) sur chaque probabilite et Dirichlet(1+a) sur pi (a = 0,5)
pour eviter les bords. Convention d'etiquetage (identifiabilite a permutation pres) : M_e = 1 est la croyance qui
rend la sonde plus souvent positive ; S = 1 est l'etat qui rend la vue documentaire de reference plus souvent positive.
"""
import itertools
import numpy as np

EPS = 1e-9


def _classes(E):
    return np.array(list(itertools.product([0, 1], repeat=1 + E)), dtype=np.int8)   # (C, 1+E)


class CrossLatent:
    def __init__(self, views, n_ext, ref_view=None, prior=0.5, n_starts=8, max_iter=500, tol=1e-7, seed=0):
        """views : liste de (nom, genre) avec genre in {'doc', 'mask', 'probe'} ; X aura la forme (N, n_ext, len(views))."""
        self.views, self.E = list(views), n_ext
        self.kind = [k for _, k in self.views]
        self.ref = ref_view if ref_view is not None else next(j for j, k in enumerate(self.kind) if k == "doc")
        self.a, self.n_starts, self.max_iter, self.tol, self.seed = prior, n_starts, max_iter, tol, seed
        self.cls = _classes(n_ext)

    # probabilites de oui par classe : (C, E, V)
    def _pyes(self, th):
        C, E, V = len(self.cls), self.E, len(self.views)
        P = np.empty((C, E, V))
        for e in range(E):
            S, M = self.cls[:, 0], self.cls[:, 1 + e]
            for v in range(V):
                s = np.zeros_like(S) if self.kind[v] == "probe" else S
                m = np.zeros_like(M) if self.kind[v] == "cleanmask" else M
                P[:, e, v] = th[e, v, s, m]
        return P

    def _loglik_items(self, X, pi, th):
        P = np.clip(self._pyes(th), EPS, 1 - EPS)
        obs = X >= 0
        Xc = np.where(obs, X, 0).astype(float)
        # log P(x | c) = somme sur (e, v) observes
        lp1, lp0 = np.log(P), np.log(1 - P)                            # (C, E, V)
        L = np.einsum("nev,cev->nc", Xc * obs, lp1) + np.einsum("nev,cev->nc", (1 - Xc) * obs, lp0)
        return L + np.log(pi + EPS)[None, :]

    def _init(self, rng):
        E, V = self.E, len(self.views)
        th = np.empty((E, V, 2, 2))
        for e in range(E):
            for v in range(V):
                if self.kind[v] == "probe":
                    lo, hi = rng.uniform(0.05, 0.35), rng.uniform(0.55, 0.9)
                    th[e, v, :, 0], th[e, v, :, 1] = lo, hi
                elif self.kind[v] == "cleanmask":
                    th[e, v, 0, :], th[e, v, 1, :] = rng.uniform(0.02, 0.15), rng.uniform(0.6, 0.95)
                else:
                    base = rng.uniform(0.02, 0.15); r1 = rng.uniform(0.6, 0.95)
                    th[e, v, 0, 0], th[e, v, 0, 1] = base, rng.uniform(base, 0.6)       # S=0 : la croyance peut faire dire oui
                    th[e, v, 1, 1], th[e, v, 1, 0] = r1, rng.uniform(0.3, r1)           # S=1 : la contre-croyance peut faire dire non
        pi = rng.dirichlet(np.ones(len(self.cls)) * 5)
        return pi, th

    def fit(self, X):
        X = np.asarray(X)
        assert X.ndim == 3 and X.shape[1] == self.E and X.shape[2] == len(self.views)
        best = None
        rng = np.random.default_rng(self.seed)
        for s in range(self.n_starts):
            pi, th = self._init(rng)
            prev = -np.inf
            for it in range(self.max_iter):
                L = self._loglik_items(X, pi, th)
                m = L.max(1, keepdims=True); R = np.exp(L - m); Z = R.sum(1, keepdims=True); R /= Z
                ll = float((np.log(Z[:, 0]) + m[:, 0]).sum())
                # M : pi et theta (comptes ponderes + a priori)
                pi = (R.sum(0) + self.a) / (R.sum() + self.a * len(self.cls))
                obs = X >= 0; Xc = np.where(obs, X, 0).astype(float)
                for e in range(self.E):
                    M = self.cls[:, 1 + e]
                    for v in range(len(self.views)):
                        o, x = obs[:, e, v].astype(float), Xc[:, e, v]
                        for sv in (0, 1):
                            for mv in (0, 1):
                                if self.kind[v] == "probe":
                                    w = R[:, M == mv].sum(1)
                                elif self.kind[v] == "cleanmask":
                                    if mv == 1:
                                        th[e, v, sv, 1] = th[e, v, sv, 0]; continue
                                    w = R[:, self.cls[:, 0] == sv].sum(1)
                                else:
                                    w = R[:, (self.cls[:, 0] == sv) & (M == mv)].sum(1)
                                th[e, v, sv, mv] = ((w * o * x).sum() + self.a) / ((w * o).sum() + 2 * self.a)
                                if self.kind[v] == "cleanmask":
                                    th[e, v, sv, 1] = th[e, v, sv, 0]
                if ll - prev < self.tol * abs(ll):
                    break
                prev = ll
            if best is None or ll > best[0]:
                best = (ll, pi.copy(), th.copy(), it)
        self.ll, self.pi, self.th, self.n_iter = best
        self._canonical()
        return self

    def _canonical(self):
        """Fixe l'etiquetage : sonde plus positive quand M_e = 1 ; vue de reference plus positive quand S = 1."""
        cls, pi, th = self.cls, self.pi.copy(), self.th.copy()
        perm_cols = list(range(1 + self.E))
        for e in range(self.E):
            pv = [v for v in range(len(self.views)) if self.kind[v] == "probe"]
            flip = (np.mean([th[e, v, 0, 1] - th[e, v, 0, 0] for v in pv]) < 0) if pv else \
                   (th[e, self.ref, :, 1].mean() < th[e, self.ref, :, 0].mean())
            if flip:
                th[e] = th[e][:, :, ::-1]
                idx = {tuple(c): k for k, c in enumerate(cls)}
                newpi = np.empty_like(pi)
                for k, c in enumerate(cls):
                    c2 = c.copy(); c2[1 + e] = 1 - c2[1 + e]; newpi[idx[tuple(c2)]] = pi[k]
                pi = newpi
        if th[:, self.ref, 1, :].mean() < th[:, self.ref, 0, :].mean():
            th = th[:, :, ::-1, :].copy()
            idx = {tuple(c): k for k, c in enumerate(cls)}
            newpi = np.empty_like(pi)
            for k, c in enumerate(cls):
                c2 = c.copy(); c2[0] = 1 - c2[0]; newpi[idx[tuple(c2)]] = pi[k]
            pi = newpi
            for v in range(len(self.views)):
                if self.kind[v] == "probe":                     # la sonde ne depend pas de S : ligne S=0 seule utilisee
                    th[:, v, 1, :] = th[:, v, 0, :]
        self.pi, self.th = pi, th

    def posterior(self, X):
        L = self._loglik_items(np.asarray(X), self.pi, self.th)
        L -= L.max(1, keepdims=True); R = np.exp(L); R /= R.sum(1, keepdims=True)
        return R

    def p_stated(self, X):
        return self.posterior(X)[:, self.cls[:, 0] == 1].sum(1)

    def p_believed(self, X):
        R = self.posterior(X)
        return np.stack([R[:, self.cls[:, 1 + e] == 1].sum(1) for e in range(self.E)], 1)

    def n_param(self):
        k = len(self.cls) - 1
        for kind in self.kind:
            k += self.E * {"doc": 4, "mask": 4, "cleanmask": 2, "probe": 2}[kind]
        return k

    def summary(self):
        out = {"loglik": self.ll, "n_iter": int(self.n_iter), "pi_S1": float(self.pi[self.cls[:, 0] == 1].sum()),
               "n_param": self.n_param()}
        for e in range(self.E):
            for v, (name, kind) in enumerate(self.views):
                t = self.th[e, v]
                out[f"e{e}_{name}"] = ({"M0": round(float(t[0, 0]), 3), "M1": round(float(t[0, 1]), 3)} if kind == "probe" else
                                       {f"S{s}M{m}": round(float(t[s, m]), 3) for s in (0, 1) for m in (0, 1)})
        return out


def dawid_skene(X, n_iter=300, a=0.5, seed=0):
    """Dawid-Skene binaire (Dawid et Skene 1979) sur les votes X (N, J) avec -1 manquant. Retourne P(vrai = 1)."""
    X = np.asarray(X); obs = X >= 0; Xc = np.where(obs, X, 0).astype(float)
    with np.errstate(invalid="ignore"):
        q = np.where(obs.sum(1) > 0, (Xc * obs).sum(1) / np.maximum(obs.sum(1), 1), 0.5)  # initialisation : vote moyen
    for _ in range(n_iter):
        p1 = (q.sum() + a) / (len(q) + 2 * a)
        sens = ((q[:, None] * Xc * obs).sum(0) + a) / ((q[:, None] * obs).sum(0) + 2 * a)
        fpr = (((1 - q)[:, None] * Xc * obs).sum(0) + a) / (((1 - q)[:, None] * obs).sum(0) + 2 * a)
        l1 = np.log(p1) + (obs * (Xc * np.log(sens) + (1 - Xc) * np.log(1 - sens))).sum(1)
        l0 = np.log(1 - p1) + (obs * (Xc * np.log(fpr) + (1 - Xc) * np.log(1 - fpr))).sum(1)
        qn = 1 / (1 + np.exp(np.clip(l0 - l1, -50, 50)))
        if np.max(np.abs(qn - q)) < 1e-8:
            q = qn; break
        q = qn
    if sens.mean() < fpr.mean():                                     # etiquetage : vrai = classe la plus votee oui
        q = 1 - q
    return q


def majority(X):
    X = np.asarray(X); obs = X >= 0
    s = (np.where(obs, X, 0)).sum(1); n = obs.sum(1)
    return np.where(n > 0, (s > n / 2) | ((s == n / 2) & (n > 0) & False), False).astype(float)
