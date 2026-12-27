"""Real-observation decision maps on the 11 stage-3 windows: pixel / GC / wGC with line-calibrated parameters,
before and after region verification (A*). env: TAG (params + A* from stage4_p1 / stage4_verify)."""
import os, sys, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage3_p1 as S3
import stage4_p1 as S
from stage4_verify import par, regions, keep_big

B, NL, NS, TAG = S.B, S.NL, S.NS, os.environ.get("TAG", "")
A = pd.read_csv(f"{B}/outputs/verify_Astar{TAG}.csv"); A = A[A.cond == "line"]
s2 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{B}/outputs/stage2/*.csv"))])[["k", "dQ"]]
rows, maps = [], []
for p, b in S3.blocks().items():
    n = b.merge(s2, on="k", how="left").sort_values(["i", "j"]).reset_index(drop=True)
    ii, jj = n.i.values, n.j.values; z = (n.ssi_mean.values - n.ssi_mean.mean()) / n.ssi_mean.std()
    grid = -np.ones((NL, NS), int); grid[ii, jj] = np.arange(len(n)); E = []
    for di, dj in ((1, 0), (0, 1)):
        a = grid[:NL - di, :NS - dj]; c = grid[di:, dj:]; m = (a >= 0) & (c >= 0); E.append(np.c_[a[m], c[m]])
    E = np.concatenate(E); dz = np.abs(z[E[:, 0]] - z[E[:, 1]]); s = np.median(dz); w = np.exp(-dz**2 / (2 * s * s)) if s > 0 else np.ones(len(dz))
    blk = dict(E=E, w=w, grid=grid); q = n.dQ.values
    for target in (0.05, 0.10):
        for m in ("pixel", "gc", "wgc"):
            pc = par(target, "line", m); Ast = int(A[(A.target == target) & (A.method == m)].A_star.iloc[0])
            P = S.predict(blk, q, pc["tau"], m, pc["lam"], pc["b"]); K = keep_big(blk, P, Ast); _, sz, nr = regions(blk, P)
            rows.append(dict(product=p, target=target, method=m, n=len(n), dQ_med=float(np.median(q)), frac0=P.mean(), frac1=K.mean(),
                             nreg0=nr, maxreg0=int(sz[1:].max()) if nr else 0, A_star=Ast))
            if target == 0.05: maps.append(pd.DataFrame(dict(product=p, method=m, i=ii, j=jj, ssi=n.ssi_mean.values, dQ=q, P0=P.astype(int), P1=K.astype(int))))
R = pd.DataFrame(rows); R.to_csv(f"{B}/outputs/real_maps_summary{TAG}.csv", index=False); pd.concat(maps).to_csv(f"{B}/outputs/real_maps{TAG}.csv", index=False)
print(R[R.target == 0.05].round(3).to_string(index=False))
