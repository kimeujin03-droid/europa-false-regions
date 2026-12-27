"""Disc-size analysis: line-calibrated pixel / GC / wGC (target 5%) and region verification A* on one-disc fields.
env TAG (params / A*), TEST. Writes outputs/disc_rows{TAG}.csv, disc_summary{TAG}.csv"""
import os, sys, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage4_p1 as S
from stage4_verify import par, regions
B, TAG = S.B, os.environ.get("TAG", "")
A = pd.read_csv(f"{B}/outputs/verify_Astar{TAG}.csv"); A = A[(A.target == 0.05) & (A.cond == "line")].set_index("method").A_star
D = pd.concat([pd.read_csv(f) for f in glob.glob(f"{B}/outputs/stage3_disc/disc_seed*.csv")])
seeds = sorted(set(D.seed) & set(S.TEST)); rows = []


def iou(blk, P, M):
    L, sz, n = regions(blk, P); g = blk["grid"]; lab = np.zeros(len(P), int); lab[g[g >= 0]] = L[g >= 0]
    hit = np.unique(lab[M & (lab > 0)]); U = np.isin(lab, hit) & (lab > 0)
    return (U & M).sum() / max((U | M).sum(), 1), int(U.sum())


for s in seeds:
    for blk in S.fields(s)["line"]:
        q0 = blk["fields"][0][3]; d = D[(D.seed == s) & (D["product"] == blk["product"])]
        g = blk["grid"]
        for size, dd in d.groupby("size"):
            q = q0.copy(); M = np.zeros(len(q), bool); idx = g[dd.i.values, dd.j.values]; q[idx] = dd.dQ.values; M[idx] = True
            for m in ("pixel", "gc", "wgc"):
                p = par(0.05, "line", m); P = S.predict(blk, q, p["tau"], m, p["lam"], p["b"])
                L, sz, n = regions(blk, P); keep = sz >= A[m]; keep[0] = False; lab = np.zeros(len(q), int); lab[g[g >= 0]] = L[g >= 0]; K = keep[lab] & (lab > 0)
                i0, u0 = iou(blk, P, M); i1, u1 = iou(blk, K, M)
                rows.append(dict(seed=s, product=blk["product"], size=size, method=m, A_star=int(A[m]), tpr0=(P & M).sum() / M.sum(), tpr1=(K & M).sum() / M.sum(),
                                 iou0=i0, iou1=i1, area1=u1, kept=bool((K & M).any())))
R = pd.DataFrame(rows); R.to_csv(f"{B}/outputs/disc_rows{TAG}.csv", index=False)
Sm = R.groupby(["method", "size"]).agg(A_star=("A_star", "first"), tpr0=("tpr0", "mean"), tpr1=("tpr1", "mean"), iou0=("iou0", "mean"), iou1=("iou1", "mean"),
                                       kept=("kept", "mean"), n=("tpr0", "size")).reset_index()
Sm.to_csv(f"{B}/outputs/disc_summary{TAG}.csv", index=False); print(Sm.round(3).to_string(index=False))
