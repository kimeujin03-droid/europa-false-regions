"""Stage-2 analysis with Paper-1 model fits (M01/M11): line eta2 of residual RMS, line-corrected 2-D block CV R2 of
PC1 (M01 residual bins) and dQ on SSI features, cyclic line-shift null (40).
    python3 stage2_residuals.py STAGE2_DIR SSI_FEATURES.csv OUT.csv
STAGE2_DIR: full output of code/stage2_p1.py (with the z01_* columns); SSI_FEATURES.csv: product, line, ssi_mean, ssi_sd,
ssi_edge in the row order of data/spectra.npz."""
import numpy as np, pandas as pd, glob, sys
S2, FEAT, OUT = sys.argv[1:4]
d = pd.concat([pd.read_csv(f) for f in glob.glob(S2 + '/*.csv')]).sort_values('k').reset_index(drop=True)
F = pd.read_csv(FEAT)
assert (F['product'].values[d.k] == d['product'].values).all() and (F.line.values[d.k] == d.line.values).all()
for c in ('ssi_mean', 'ssi_sd', 'ssi_edge'): d[c] = F[c].values[d.k]
Z = d[[f'z01_{i}' for i in range(60)]].to_numpy(float)
rng = np.random.default_rng(7)
def lc(y, ln): return y - pd.Series(y).groupby(ln).transform('mean').values
def eta2(v, g): m = pd.Series(v).groupby(g).transform('mean').values; return 1 - np.sum((v - m)**2) / np.sum((v - v.mean())**2)
def bcv(y, X, blk):
    pred = np.empty(len(y))
    for b in np.unique(blk):
        te = blk == b; A = np.c_[np.ones((~te).sum()), X[~te]]; co = np.linalg.lstsq(A, y[~te], rcond=None)[0]; pred[te] = np.c_[np.ones(te.sum()), X[te]] @ co
    return 1 - np.mean((y - pred)**2) / np.var(y)
rows = []
for p, g in d.groupby('product', sort=False):
    ix = g.index.values; z = Z[ix]; cov = np.isfinite(z).mean(0) >= 0.9; zz = z[:, cov]; zz = np.where(np.isfinite(zz), zz, np.nanmean(zz, 0)); zz -= zz.mean(0)
    u, s, vt = np.linalg.svd(zz, full_matrices=False); pc1 = u[:, 0] * s[0]
    X = g[['ssi_mean', 'ssi_sd', 'ssi_edge']].to_numpy(float); ok = np.isfinite(X).all(1); X = (X - X[ok].mean(0)) / X[ok].std(0)
    ln = g.line.values; sm = g['sample'].values; blk = (ln // 8) * 100 + sm // 10
    o = dict(product=p, n=len(g), rms01_med=g.rms01.median(),
             eta_rms_new=eta2(g.rms01.values, ln),
             pc1_var=s[0]**2 / np.sum(s**2), dQ_med=g.dQ.median(),
             T_med=g.T01.median(), c_med=g.c01.median(), Dice_med=g.Dice01.median(), wsao_med=g.w_sao11.median())
    for nm, y in (('pc1', pc1), ('dq', g.dQ.values)):
        yl = lc(y, ln); o[f'{nm}_eta_line'] = eta2(y, ln); o[f'{nm}_lc_blockcv'] = bcv(yl[ok], X[ok], blk[ok])
        L = np.unique(ln); src = {(a, b): i for i, (a, b) in enumerate(zip(ln, sm))}; nl = []
        for _ in range(40):
            k = rng.integers(len(L) // 4, 3 * len(L) // 4); mp = dict(zip(L, np.roll(L, k)))
            idx = np.array([src.get((mp[a], b), -1) for a, b in zip(ln, sm)]); gg = ok & (idx >= 0) & ok[np.maximum(idx, 0)]
            nl.append(bcv(yl[gg], X[np.maximum(idx, 0)][gg], blk[gg]))
        o[f'{nm}_null_q95'] = np.quantile(nl, .95)
    rows.append(o)
T = pd.DataFrame(rows)
T.to_csv(OUT, index=False, float_format='%.3f'); pd.set_option('display.width', 250)
print(T.round(2).to_string())
