"""Lambda curve for Graph Cut: for every lambda in LAMS, b calibrated to FPR 5% on the calibration nulls (seeds CAL),
then on test seeds: max / median per-window max false region (SAO-free), mean TPR, and A* (q95 of per-window max
false region on the calibration nulls with the same tau, lambda, b).  Output outputs/lamcurve<TAG>.csv"""
import numpy as np, pandas as pd
from scipy.ndimage import label as cc
import stage4_p1 as S

def maxfalse(blk, q, tau, lam, b, method):
    P = S.predict(blk, q, tau, method, lam, b); g = blk["grid"]; im = np.zeros((S.NL, S.NS), bool); im[g >= 0] = P[g[g >= 0]]
    L, nr = cc(im); return int(np.bincount(L.ravel())[1:].max()) if nr else 0

Fc = {s: S.fields(s) for s in S.CAL}; Ft = {s: S.fields(s) for s in S.TEST}; rows = []
for cnd in S.CONDS:
    Fcal = [blk for s in S.CAL for blk in Fc[s][cnd]]; Fn = S.null_only(Fcal)
    tau = float(np.quantile(np.concatenate([x[3] for blk in Fn for x in blk["fields"]]), 0.95))
    pix_c = [maxfalse(blk, x[3], tau, 0, 0, "pixel") for blk in Fn for x in blk["fields"]]
    pix_t = [maxfalse(blk, x[3], tau, 0, 0, "pixel") for s in S.TEST for blk in S.null_only(Ft[s][cnd]) for x in blk["fields"]]
    rows.append(dict(cond=cnd, method="pixel", lam=0.0, b=0.0, Astar=float(np.quantile(pix_c, .95)), max_test=max(pix_t), med_test=float(np.median(pix_t))))
    for method in ("gc", "wgc"):
        for lam in S.LAMS:
            lo, hi = -10.0, 30.0
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                if S.fpr(Fn, tau, method, lam, mid) > 0.05: lo = mid
                else: hi = mid
            b = hi
            mc = [maxfalse(blk, x[3], tau, lam, b, method) for blk in Fn for x in blk["fields"]]
            mt = [maxfalse(blk, x[3], tau, lam, b, method) for s in S.TEST for blk in S.null_only(Ft[s][cnd]) for x in blk["fields"]]
            tp = np.mean([(S.predict(blk, q, tau, method, lam, b) & M).sum() / M.sum() for s in S.TEST for blk in Ft[s][cnd] for pt, f, M, q in blk["fields"] if pt != "none"])
            fpt = S.fpr([blk for s in S.TEST for blk in S.null_only(Ft[s][cnd])], tau, method, lam, b)
            rows.append(dict(cond=cnd, method=method, lam=lam, b=b, Astar=float(np.quantile(mc, .95)), max_test=max(mt), med_test=float(np.median(mt)), tpr_test=tp, fpr_test=fpt))
            print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(S.B + "/outputs/lamcurve" + S.TAG + ".csv", index=False)
