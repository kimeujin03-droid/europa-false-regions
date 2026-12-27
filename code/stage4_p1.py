"""Stage 4 for the Paper 1 model (stage3_p1 scores; 11 map-mode windows; conditions indep, spatial, line; env CAL, TEST).
Original: Stage 4 (PROTOCOL.md): pixel-wise threshold vs Graph Cut (4-neighbour Potts) vs SSI-weighted Graph Cut on the
stage-3 fields.  Unary u = dQ - tau - b; edges between 4-neighbours present in the block, weight lam (Potts) or
lam * w_ij, w_ij = exp(-(z_i - z_j)^2 / (2 s^2)), z = block-standardised SSI brightness, s = median |dz| over edges.
Calibration on validation seeds 101, 102: tau = (1 - FPR) quantile of null dQ; for each lam the bias b that gives the
target false-positive rate on the null (SAO-free) fields; lam chosen by the mean true-positive rate over both mask
patterns and all fractions.  'per-condition' calibration (main) and 'indep-fixed' (indep parameters used for all).
    python3 stage4_eval.py"""
import os, glob, numpy as np, pandas as pd, maxflow
from scipy.ndimage import label as cc
H = os.path.dirname(os.path.abspath(__file__)); B = os.environ.get("P1PKG", os.path.abspath(os.path.join(H, ".."))); D = B + "/outputs/stage3"
CAL = tuple(int(x) for x in os.environ.get("CAL", "101,102").split(",")); TEST = tuple(int(x) for x in os.environ.get("TEST", "1,2,3,4").split(","))
CONDS = tuple(os.environ.get("CONDS", "indep,spatial,line").split(",")); PATS = ("terrain", "discs")
NBLK = 11
EXCL = tuple(x for x in os.environ.get("EXCL", "").split(",") if x); TAG = os.environ.get("TAG", "")
TEST = tuple(t for t in TEST if len(glob.glob(f"{D}/scores_seed{t}_*.csv")) == NBLK)  # only complete test seeds
print("test seeds used", TEST, flush=True)
LAMS = (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0); NL, NS = 40, 20


def fields(seed):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{D}/scores_seed{seed}_*.csv"))]); out = {}
    for cnd in CONDS:
        dc = d[d.cond == cnd]; per = []
        for p, g in dc.groupby("product"):
            if p in EXCL: continue
            n = g[g.pattern == "none"].sort_values("k").reset_index(drop=True); key = {k: r for r, k in enumerate(n.k)}
            ii, jj = n.i.values, n.j.values; z = (n.ssi.values - n.ssi.mean()) / n.ssi.std()
            grid = -np.ones((NL, NS), int); grid[ii, jj] = np.arange(len(n)); E = []
            for di, dj in ((1, 0), (0, 1)):
                a = grid[:NL - di, :NS - dj]; b = grid[di:, dj:]; m = (a >= 0) & (b >= 0); E.append(np.c_[a[m], b[m]])
            E = np.concatenate(E); dz = np.abs(z[E[:, 0]] - z[E[:, 1]]); s = np.median(dz); w = np.nan_to_num(np.exp(-dz**2 / (2 * s * s)), nan=1.0) if s > 0 else np.ones(len(dz))
            fl = [("none", 0.0, np.zeros(len(n), bool), n.dQ.values)]
            for pt in PATS:
                M = n[f"m_{pt}"].values.astype(bool)
                for f, gf in g[g.pattern == pt].groupby("f"):
                    q = n.dQ.values.copy(); q[[key[k] for k in gf.k]] = gf.dQ.values; fl.append((pt, f, M, q))
            per.append(dict(product=p, E=E, w=w, grid=grid, fields=fl))
        out[cnd] = per
    return out


def gc(u, E, wt):
    if wt is None: return u > 0
    g = maxflow.Graph[float](); nodes = g.add_nodes(len(u))
    for (a, b), c in zip(E, wt): g.add_edge(int(a), int(b), c, c)
    for i, x in enumerate(u): g.add_tedge(i, max(-x, 0), max(x, 0))
    g.maxflow(); return np.array([g.get_segment(i) == 1 for i in range(len(u))])


def predict(blk, q, tau, method, lam, b):
    u = q - tau - b
    if method == "pixel": return u > 0
    wt = np.full(len(blk["E"]), lam) if method == "gc" else lam * blk["w"]; return gc(u, blk["E"], wt)


def fpr(F, tau, method, lam, b):
    fp = n = 0
    for blk in F:
        for pt, f, M, q in blk["fields"]:
            P = predict(blk, q, tau, method, lam, b); fp += (P & ~M).sum(); n += (~M).sum()
    return fp / n


def null_only(F):
    return [dict(blk, fields=[x for x in blk["fields"] if x[0] == "none"]) for blk in F]


def calib(F, method, target):
    q0 = np.concatenate([x[3] for blk in F for x in blk["fields"] if x[0] == "none"]); tau = float(np.quantile(q0, 1 - target))
    if method == "pixel": return dict(tau=tau, lam=0.0, b=0.0)
    best = None; Fn = null_only(F)
    for lam in LAMS:
        lo, hi = -10.0, 30.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if fpr(Fn, tau, method, lam, mid) > target: lo = mid
            else: hi = mid
        tp = np.mean([(predict(blk, q, tau, method, lam, hi) & M).sum() / M.sum() for blk in F for pt, f, M, q in blk["fields"] if pt != "none"])
        if best is None or tp > best["tpr_cal"]: best = dict(tau=tau, lam=lam, b=hi, tpr_cal=tp)
    return best


def evaluate(F, cnd, method, par, tag, target):
    rows = []
    for seed, FF in F.items():
        for blk in FF[cnd]:
            for pt, f, M, q in blk["fields"]:
                P = predict(blk, q, par["tau"], method, par["lam"], par["b"])
                r = dict(target=target, calib=tag, cond=cnd, method=method, seed=seed, product=blk["product"], pattern=pt, f=f,
                         fp=int((P & ~M).sum()), nbg=int((~M).sum()), tp=int((P & M).sum()), npos=int(M.sum()))
                g = blk["grid"]; im = np.zeros((NL, NS), bool); im[g >= 0] = (P & ~M)[g[g >= 0]]
                L, nr = cc(im); sz = np.bincount(L.ravel())[1:] if nr else np.zeros(1, int)
                r["false_max"] = int(sz.max()); r["false_px_in_regions"] = int(sz.sum()); r["false_ge5"] = int((sz >= 5).sum())
                if pt == "none": r["false_regions"] = nr
                rows.append(r)
    return rows


if __name__ == "__main__":
    Fc = {s: fields(s) for s in CAL}; Ft = {s: fields(s) for s in TEST}; rows, pars = [], []
    for target in (0.05, 0.10):
        P = {}
        for cnd in CONDS:
            Fcal = [blk for s in CAL for blk in Fc[s][cnd]]
            for m in ("pixel", "gc", "wgc"):
                P[(cnd, m)] = calib(Fcal, m, target); pars.append(dict(target=target, cond=cnd, method=m, **P[(cnd, m)])); print(pars[-1], flush=True)
        for cnd in CONDS:
            for m in ("pixel", "gc", "wgc"):
                rows += evaluate(Ft, cnd, m, P[(cnd, m)], "per-condition", target)
                if cnd != "indep" and ("indep", m) in P: rows += evaluate(Ft, cnd, m, P[("indep", m)], "indep-fixed", target)
    pd.DataFrame(pars).to_csv(B + "/outputs/stage4p1_params" + TAG + ".csv", index=False)
    R = pd.DataFrame(rows); R.to_csv(B + "/outputs/stage4p1_rows" + TAG + ".csv", index=False)
    S = R.groupby(["target", "calib", "cond", "method", "pattern", "f"]).agg(fp=("fp", "sum"), nbg=("nbg", "sum"), tp=("tp", "sum"), npos=("npos", "sum"),
                                                                           false_regions=("false_regions", "sum"), false_max=("false_max", "max"),
                                                                           false_max_med=("false_max", "median"), false_ge5=("false_ge5", "sum")).reset_index()
    S["FPR"] = (S.fp / S.nbg).round(3); S["TPR"] = (S.tp / S.npos.replace(0, np.nan)).round(3)
    S.drop(columns=["fp", "nbg", "tp", "npos"]).to_csv(B + "/outputs/stage4p1_summary" + TAG + ".csv", index=False)
    print(S[(S.target == 0.05)].drop(columns=["fp", "nbg", "tp", "npos"]).to_string(index=False))
    # seed-to-seed uncertainty of method differences (mean TPR over patterns and fractions, per test seed)
    T = R[(R.pattern != "none") & (R.calib == "per-condition")].groupby(["target", "cond", "method", "seed"]).apply(lambda g: g.tp.sum() / g.npos.sum()).unstack("method")
    T["gc_minus_pixel"] = T.gc - T.pixel; T["wgc_minus_gc"] = T.wgc - T.gc
    U = T.groupby(["target", "cond"])[["gc_minus_pixel", "wgc_minus_gc"]].agg(["mean", "std", "count"]); U.to_csv(B + "/outputs/stage4p1_seeddiff" + TAG + ".csv"); print(U.round(3))
