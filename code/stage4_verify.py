"""Region verification (A*) on top of stage 4 (Paper 1 model, v3 SSI).
A* per (method, condition setting) = q95 over calibration windows of the largest false region in SAO-free fields with line-direction error,
evaluated with that setting (tau, lambda, b). Regions smaller than A* are dropped. Also real-observation maps.
env: CAL, TEST, TAG (reads outputs/stage4p1_params{TAG}.csv)."""
import os, sys, glob
import numpy as np, pandas as pd
from scipy.ndimage import label
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage4_p1 as S

B, NL, NS = S.B, S.NL, S.NS
TAG = os.environ.get("TAG", "")
CAL, TEST = S.CAL, S.TEST
PAR = pd.read_csv(f"{B}/outputs/stage4p1_params{TAG}.csv")
METHODS = ("pixel", "gc", "wgc")


def par(target, cnd, m):
    r = PAR[(PAR.target == target) & (PAR.cond == cnd) & (PAR.method == m)].iloc[0]; return dict(tau=r.tau, lam=r.lam, b=r.b)


def regions(blk, P):
    g = blk["grid"]; im = np.zeros((NL, NS), bool); im[g >= 0] = P[g[g >= 0]]
    L, n = label(im); sz = np.bincount(L.ravel()); return L, sz, n


def keep_big(blk, P, A):
    L, sz, n = regions(blk, P); ok = sz >= A; ok[0] = False; g = blk["grid"]; K = np.zeros_like(P)
    K[g[g >= 0]] = ok[L[g >= 0]]; return K


if __name__ == "__main__":
    Fc = {s: S.fields(s) for s in CAL}; Ft = {s: S.fields(s) for s in TEST}; Astar, rows = [], []
    for target in (0.05, 0.10):
        for m in METHODS:
            for cnd in S.CONDS:
                pc = par(target, cnd, m); mx = []  # A* for THIS setting, from line-error calibration nulls
                for s in CAL:
                    for blk in Fc[s]["line"]:
                        q = blk["fields"][0][3]; P = S.predict(blk, q, pc["tau"], m, pc["lam"], pc["b"]); _, sz, n = regions(blk, P)
                        mx.append(int(sz[1:].max()) if n else 0)
                A = int(np.ceil(np.quantile(mx, 0.95)))  # keep regions with size >= A*
                Astar.append(dict(target=target, cond=cnd, method=m, lam=pc["lam"], b=pc["b"], A_star=A, q95=float(np.quantile(mx, 0.95)), cal_max=max(mx), n_win=len(mx)))
                for s, FF in Ft.items():
                    for blk in FF[cnd]:
                        for pt, f, M, q in blk["fields"]:
                            P = S.predict(blk, q, pc["tau"], m, pc["lam"], pc["b"]); K = keep_big(blk, P, A)
                            _, sz0, n0 = regions(blk, P & ~M); _, sz1, n1 = regions(blk, K & ~M)
                            rows.append(dict(target=target, cond=cnd, method=m, seed=s, product=blk["product"], pattern=pt, f=f,
                                             tp0=int((P & M).sum()), tp1=int((K & M).sum()), npos=int(M.sum()), fp0=int((P & ~M).sum()),
                                             fp1=int((K & ~M).sum()), nbg=int((~M).sum()), nreg0=n0, nreg1=n1,
                                             fmax0=int(sz0[1:].max()) if n0 else 0, fmax1=int(sz1[1:].max()) if n1 else 0))
    A = pd.DataFrame(Astar); A.to_csv(f"{B}/outputs/verify_Astar{TAG}.csv", index=False); print(A.to_string(index=False))
    R = pd.DataFrame(rows); R.to_csv(f"{B}/outputs/verify_rows{TAG}.csv", index=False)
    pos = R[R.pattern != "none"].groupby(["target", "cond", "method"]).agg(tp0=("tp0", "sum"), tp1=("tp1", "sum"), npos=("npos", "sum"), fp0=("fp0", "sum"), fp1=("fp1", "sum"), nbg=("nbg", "sum"))
    nul = R[R.pattern == "none"].groupby(["target", "cond", "method"]).agg(fp0n=("fp0", "sum"), fp1n=("fp1", "sum"), nbgn=("nbg", "sum"), nreg0=("nreg0", "sum"), nreg1=("nreg1", "sum"), fmax0=("fmax0", "max"), fmax1=("fmax1", "max"), win_with_false1=("nreg1", lambda x: int((x > 0).sum())), nwin=("nreg1", "size"))
    T = pos.join(nul)
    T["TPR0"] = T.tp0 / T.npos; T["TPR1"] = T.tp1 / T.npos; T["retain"] = T.tp1 / T.tp0
    T["FPR0"] = T.fp0n / T.nbgn; T["FPR1"] = T.fp1n / T.nbgn; T["false_px_removed"] = 1 - T.fp1n / T.fp0n; T["false_reg_removed"] = 1 - T.nreg1 / T.nreg0
    T = T.reset_index(); T.to_csv(f"{B}/outputs/verify_summary{TAG}.csv", index=False)
    print(T[["target", "cond", "method", "TPR0", "TPR1", "retain", "FPR0", "FPR1", "false_reg_removed", "false_px_removed", "fmax0", "fmax1", "win_with_false1", "nwin"]].round(3).to_string(index=False))
    # by pattern / fraction (target 5%)
    G = R[(R.pattern != "none") & (R.target == 0.05)].groupby(["cond", "method", "pattern", "f"]).agg(tp0=("tp0", "sum"), tp1=("tp1", "sum"), npos=("npos", "sum"))
    G["TPR0"] = G.tp0 / G.npos; G["TPR1"] = G.tp1 / G.npos; G.reset_index().to_csv(f"{B}/outputs/verify_bypattern{TAG}.csv", index=False)
    print(G[["TPR0", "TPR1"]].round(3).unstack("method").to_string())
