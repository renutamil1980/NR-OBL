"""Nephropsis rosea Optimizer with Opposition-Based Learning (NR-OBL).

Biological metaphor (rosy lobsterette, *Nephropsis rosea*, a deep-sea
nephropid lobster of the western Atlantic):

1. Burrow dwelling        -> every lobster owns a burrow (its personal best);
                              moves are accepted only if they improve the
                              burrow (greedy "burrow return").
2. Antennal chemosensing  -> long, thin antennae sense food-odour plumes; the
                              search moves toward one of the p-best food
                              sources plus a scaled odour-gradient (difference
                              of two conspecifics).  Antennal sensitivity (F)
                              and burrow fidelity (CR) self-adapt from the
                              successful moves (success-history memory).
3. Mating after moulting  -> females (lower-ranked half) pair with dominant
                              males (upper-ranked half); the offspring is
                              sampled around the male along the male-female
                              axis (spermatophore transfer + recombination).
4. Moulting               -> elite lobsters shed the carapace and re-grow
                              around their current position with a step that
                              shrinks over time (fine local exploitation).
5. Tail-flip escape       -> lobsters trapped (no improvement for L moves)
                              perform a caridoid tail-flip: a Levy jump
                              relative to the best burrow.
6. Opposition-Based Learning (OBL) -> opposition-based initialisation and
                              quasi-opposition generation jumping inside the
                              dynamic (current population) bounds, plus an
                              elite opposite probe each iteration.

Each operator can be disabled to build the ablation variants.
"""
import numpy as np
from .core import levy, greedy


def nrobl(P, N=30, rng=None, Jr=0.5, p=0.1, L=None,
          use_obl=True, use_mating=True, use_moult=True, use_escape=True,
          use_adapt=True, moult_frac=0.3, trace=None):
    """Run NR-OBL on a :class:`~nrobl.core.Problem`.

    Parameters
    ----------
    Jr : float   OBL generation-jumping rate.
    p  : float   fraction of the population regarded as p-best food sources.
    L  : int     stagnation limit before a tail-flip (default max(10, dim)).
    trace : dict optional dict that receives diversity / OBL statistics.
    """
    rng = rng or np.random.default_rng()
    d = P.dim
    span = P.ub - P.lb
    L = L or max(10, d)

    # ---------------- opposition-based initialisation ----------------------
    X = P.random_pop(N, rng)
    fit = P(X)
    if use_obl:
        OX = P.clip(P.lb + P.ub - X)
        fo = P(OX)
        allX = np.vstack([X, OX])
        allf = np.concatenate([fit, fo])
        idx = np.argsort(allf)[:N]
        X, fit = allX[idx], allf[idx]

    muF, muCR = 0.5, 0.5
    archive = np.empty((0, d))
    stag = np.zeros(N, dtype=int)
    it = 0
    if trace is not None:
        trace.setdefault("fe", []); trace.setdefault("div", [])
        trace.setdefault("obl_tries", 0); trace.setdefault("obl_success", 0)
        trace.setdefault("phase_success", {"forage": 0, "mate": 0, "moult": 0, "escape": 0, "obl": 0})
        trace.setdefault("phase_tries", {"forage": 0, "mate": 0, "moult": 0, "escape": 0, "obl": 0})

    while not P.done:
        it += 1
        tau = P.fe / P.max_fe                       # normalised time
        order = np.argsort(fit)
        X, fit, stag = X[order], fit[order], stag[order]

        # ---------- (1) antennal chemosensory foraging --------------------
        if use_adapt:
            F = muF + 0.1 * np.tan(np.pi * (rng.random(N) - 0.5))
            while np.any(F <= 0):
                bad = F <= 0
                F[bad] = muF + 0.1 * np.tan(np.pi * (rng.random(bad.sum()) - 0.5))
            F = np.minimum(F, 1.0)
            CR = np.clip(rng.normal(muCR, 0.1, N), 0, 1)
        else:
            F = np.full(N, 0.5); CR = np.full(N, 0.9)
        npb = max(2, int(round(p * N)))
        pb = X[rng.integers(0, npb, N)]
        r1 = rng.integers(0, N - 1, N); r1 += r1 >= np.arange(N)
        pool = np.vstack([X, archive]) if len(archive) else X
        r2 = rng.integers(0, len(pool), N)
        V = X + F[:, None] * (pb - X) + F[:, None] * (X[r1] - pool[r2])
        V = np.where(V < P.lb, (X + P.lb) / 2, V)
        V = np.where(V > P.ub, (X + P.ub) / 2, V)
        mask = rng.random((N, d)) < CR[:, None]
        mask[np.arange(N), rng.integers(0, d, N)] = True
        U = np.where(mask, V, X)
        fu = P(U)
        succ = fu < fit
        if trace is not None:
            trace["phase_tries"]["forage"] += N; trace["phase_success"]["forage"] += int(succ.sum())
        if succ.any():
            archive = np.vstack([archive, X[succ]])
            if len(archive) > N:
                archive = archive[rng.choice(len(archive), N, replace=False)]
            if use_adapt:
                w = fit[succ] - fu[succ]
                w = w / (w.sum() + 1e-300)
                SF, SCR = F[succ], CR[succ]
                muF = 0.9 * muF + 0.1 * (np.sum(w * SF ** 2) / (np.sum(w * SF) + 1e-300))
                muCR = 0.9 * muCR + 0.1 * np.sum(w * SCR)
        X, fit, _ = greedy(X, fit, U, fu)
        stag = np.where(succ, 0, stag + 1)
        if P.done:
            break

        # ---------- (2) mating of post-moult females with dominant males ---
        if use_mating:
            h = N // 2
            fem = np.arange(h, N)
            male = rng.integers(0, h, len(fem))
            sig = 0.5 * (1 - tau) + 0.05
            beta = rng.normal(0, sig, (len(fem), 1))
            gamma = rng.random((len(fem), d)) < 0.5
            axis = X[male] - X[fem]
            child = X[male] + beta * axis
            child = np.where(gamma, child, X[fem] + rng.random((len(fem), 1)) * axis)
            fc = P(child)
            s = fc < fit[fem]
            if trace is not None:
                trace["phase_tries"]["mate"] += len(fem); trace["phase_success"]["mate"] += int(s.sum())
            Xc = P.clip(child)
            X[fem[s]] = Xc[s]; fit[fem[s]] = fc[s]
            stag[fem[s]] = 0
            if P.done:
                break

        # ---------- (3) moulting of the elite (local exploitation) --------
        if use_moult:
            k = max(2, int(round(moult_frac * N)))
            rad = (1 - tau) ** 2 * np.std(X, axis=0) + 1e-12 * span
            E = X[:k]
            # carapace re-growth: Gaussian step scaled by population spread
            grow = E + rng.normal(size=(k, d)) * rad * rng.random((k, 1))
            # moult size change: multiplicative factor U(0,2) (mean 1) on a
            # random subset of body segments (dimensions)
            pm = np.array([min(1.0, 2.0 / d), 0.5, 1.0])[rng.integers(0, 3, (k, 1))]
            seg = rng.random((k, d)) < pm
            size = np.where(seg, 2 * rng.random((k, d)), 1.0)
            shrink = E * size
            M = np.where(rng.random((k, 1)) < 0.5, grow, shrink)
            fm = P(M)
            s = fm < fit[:k]
            if trace is not None:
                trace["phase_tries"]["moult"] += k; trace["phase_success"]["moult"] += int(s.sum())
            Mc = P.clip(M)
            X[:k][s] = Mc[s]; fit[:k][s] = fm[s]
            if P.done:
                break

        # ---------- (4) tail-flip escape of trapped lobsters --------------
        if use_escape:
            trapped = np.where(stag >= L)[0]
            trapped = trapped[trapped != np.argmin(fit)]
            if len(trapped):
                best = X[np.argmin(fit)]
                nt = len(trapped)
                # local tail-flip: Levy jump around the best burrow
                J1 = best + 0.05 * levy(rng, (nt, d)) * span * (1 - tau) + \
                    rng.random((nt, 1)) * (X[trapped] - best)
                # long-range flip: quasi-opposite point in the full habitat
                Ox = P.lb + P.ub - X[trapped]
                cen = (P.lb + P.ub) / 2
                J2 = cen + rng.random((nt, d)) * (Ox - cen) + 0.1 * span * rng.normal(size=(nt, d))
                J = np.where(rng.random((nt, 1)) < 0.5, J1, J2)
                fj = P(J)
                if trace is not None:
                    trace["phase_tries"]["escape"] += len(trapped)
                    trace["phase_success"]["escape"] += int((fj < fit[trapped]).sum())
                X[trapped] = P.clip(J); fit[trapped] = fj
                stag[trapped] = 0
                if P.done:
                    break

        # ---------- (5) opposition-based generation jumping ---------------
        if use_obl:
            best_i = np.argmin(fit)
            a, b = X.min(axis=0), X.max(axis=0)
            if rng.random() < Jr:
                OX = a + b - X
                c = (a + b) / 2
                QO = c + rng.random((N, d)) * (OX - c)          # quasi-opposite (dynamic bounds)
                cf = (P.lb + P.ub) / 2
                QR = cf + rng.random((N, d)) * (X - cf)         # quasi-reflected (full habitat)
                QX = np.where(rng.random((N, 1)) < 0.5, QO, QR)
                fq = P(QX)
                allX = np.vstack([X, P.clip(QX)])
                allf = np.concatenate([fit, fq])
                idx = np.argsort(allf)[:N]
                n_new = int(np.sum(idx >= N))
                if trace is not None:
                    trace["obl_tries"] += N; trace["obl_success"] += n_new
                    trace["phase_tries"]["obl"] += N; trace["phase_success"]["obl"] += n_new
                newstag = np.concatenate([stag, np.zeros(N, dtype=int)])
                X, fit, stag = allX[idx], allf[idx], newstag[idx]
            else:                                              # elite opposite probe
                eo = a + b - X[best_i]
                eo = eo + rng.random(d) * (X[best_i] - eo) * rng.random()
                fe_ = P(eo[None])[0]
                if trace is not None:
                    trace["obl_tries"] += 1; trace["phase_tries"]["obl"] += 1
                worst = np.argmax(fit)
                if fe_ < fit[worst]:
                    X[worst] = P.clip(eo[None])[0]; fit[worst] = fe_; stag[worst] = 0
                    if trace is not None:
                        trace["obl_success"] += 1; trace["phase_success"]["obl"] += 1

        if trace is not None:
            trace["fe"].append(P.fe)
            trace["div"].append(float(np.mean(np.abs(np.median(X, axis=0) - X))))
            if trace.get("store_pop"):
                trace.setdefault("pops", []).append(X.copy())
                trace.setdefault("fits", []).append(fit.copy())
    return P.best_x, P.best_f


ABLATION_VARIANTS = {
    "NR-OBL": {},
    "NR (no OBL)": {"use_obl": False},
    "NR-OBL w/o mating": {"use_mating": False},
    "NR-OBL w/o moulting": {"use_moult": False},
    "NR-OBL w/o tail-flip": {"use_escape": False},
    "NR-OBL w/o adaptation": {"use_adapt": False},
}
