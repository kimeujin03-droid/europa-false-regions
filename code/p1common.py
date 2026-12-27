"""Paper 2 with the Paper 1 forward model (europa-fisher-salts, envd.model), hypotheses M01 vs M11.
M11 = Paper 1 H1 (ice with crystalline fraction c + SAO + 6 salts); M01 = M11 with the SAO weight fixed at 0.
Per-pixel temperature prior = Paper 1 tprior3 (Lange 2026 maps, thermal model, KDE 2 K); c ~ U(0,1) (Paper 1 baseline);
other priors, wavelength range (1.3-2.5 um), sigma, LSF and MAP procedure as Paper 1 (run_e12.py: nrand=1, H1 started from H0).
Score dQ = max log posterior(M11) - max log posterior(M01) >= 0."""
import os, sys, numpy as np, pandas as pd
B = os.environ.get("P1PKG", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, B + "/europa-fisher-salts")
from envd import model as M  # noqa: E402
_z = np.load(B + "/data/spectra.npz", allow_pickle=True); S = {k: _z[k] for k in _z.files}; _z.close()
GEO = pd.read_csv(B + "/data/geometry.csv")  # product,line,sample,lat,lon_w,inc,emi,pha (row order = spectra.npz)
TS = np.load(B + "/data/tprior3_p2.npz", allow_pickle=True)["Tsamp"]
LS = {"17e008ti", "17e010ti", "17e011ti"}
EDGES = np.arange(1.30, 2.5001, 0.02)
C_AB = (1.0, 1.0)


class P01(M.Problem):
    def bounds(self):
        lo, hi = super().bounds(); hi = hi.copy(); hi[1] = 0.0; return lo, hi
    def prior_mode_phi(self):
        p = super().prior_mode_phi(); p[1] = 0.0; return p
    def prior_draw(self, rng):
        p = super().prior_draw(rng); p[1] = 0.0; return p


def problems(k, y=None):
    r = GEO.iloc[k]; p = S["product"][k]
    wl, sg = S["wl"][k].astype(float), S["sigma"][k].astype(float); y = S["y"][k].astype(float) if y is None else y
    kw = dict(Tsamp=TS[k], c_ab=C_AB)
    return P01(wl, y, sg, r.inc, r.emi, p in LS, "H1", **kw), M.Problem(wl, y, sg, r.inc, r.emi, p in LS, "H1", **kw)


def fit_pair(A, Bp, seed):
    rng = np.random.default_rng(seed)
    xa, va = A.fit(rng=rng, nrand=1)
    xb, vb = Bp.fit(rng=rng, starts=[xa], nrand=1)
    if vb < va: xb, vb = xa, va  # nested: M01 solution is feasible in M11
    return xa, va, xb, vb


def binz(P, phi):
    z = (P.y - P.predict(phi)[0]) / P.sg; zb = np.full(len(EDGES) - 1, np.nan); idx = np.digitize(P.wl, EDGES) - 1
    ok = P.mask & (idx >= 0) & (idx < len(zb))
    for i in np.unique(idx[ok]): zb[i] = z[ok & (idx == i)].mean()
    return zb
