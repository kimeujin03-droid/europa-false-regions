"""Null-distribution diagnostic: SAO-free line-error fields of one seed, regenerated with alternative error bases.
Conditions (env CONDS, default B,C,D,E):
  A  M11 basis, 3 PCs, Lam = ev - 1, noise sigma*t4                 (current stage 3)
  B  M01 basis, 3 PCs, Lam = ev - 1, noise sigma*t4
  C  M11 basis, 10 PCs, Lam = ev - floor, noise kappa*sigma*t4
  D  M01 basis, 10 PCs, Lam = ev - floor, noise kappa*sigma*t4
  E  M11 basis, 3 PCs, Lam = ev - floor, noise kappa*sigma*t4
floor = median eigenvalue of the basis PCA (white-noise level of binned z); kappa sets the binned noise variance of
kappa*t4 equal to floor (kappa^2 * 2 * mean(1/m) = floor, m = channels per 0.02 um bin).  Same pixels as stage3_alpha.py.
    python3 stage3_nulldiag.py SEED      env NW, NPX (default 100), CONDS"""
import os, sys, zlib, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage3_p1 as S3
C, M = S3.C, S3.M
OUT = C.B + "/outputs/stage3_nulldiag"; os.makedirs(OUT, exist_ok=True)
NPX = int(os.environ.get("NPX", 100)); CONDS = os.environ.get("CONDS", "B,C,D,E").split(",")
INV_M = 0.723
SPEC = {"A": ("basis_p1", 3, "one"), "B": ("basis_m01", 3, "one"), "C": ("basis_p1", 10, "floor"),
        "D": ("basis_m01", 10, "floor"), "E": ("basis_p1", 3, "floor")}
BASES = {}


def init():
    S3.init()
    for nm in ("basis_p1", "basis_m01"):
        z = np.load(C.B + f"/data/{nm}.npz"); ev = z["ev"]; fl = float(np.median(ev))
        BASES[nm] = dict(B=z["B"], ev=ev, floor=fl, kappa=float(np.sqrt(fl / (2 * INV_M))))


def setting(cond):
    nm, npc, mode = SPEC[cond]; b = BASES[nm]
    lam = np.maximum(b["ev"][:npc] - (1.0 if mode == "one" else b["floor"]), 0)
    return b["B"][:, :npc], lam, (1.0 if mode == "one" else b["kappa"])


def work(job):
    k, cond, (vbg, cc, Di, Dn, T, s, a0, a1, g, eps) = job
    Bas, lam, kap = setting(cond); npc = Bas.shape[1]; coef = g[:npc] * np.sqrt(lam)
    A0, _ = C.problems(k); wl_full = C.S["wl"][k].astype(float); keep = wl_full >= M.BAND_MIN
    Bw = np.stack([np.interp(A0.wl, S3.MID, Bas[:, q], left=0, right=0) for q in range(npc)], 1); r = C.GEO.iloc[k]
    w = np.r_[vbg[0], 0.0, vbg[1:]][None]
    R = M.reflectance(w, S3.PARTS, np.array([T]), np.array([Di]), np.array([Dn]), np.array([cc]), r.inc, r.emi, A0.ls)
    y = s * (R @ A0.M.T)[0] + a0 + a1 * A0.x + kap * A0.sg * eps[:A0.wl.size] + A0.sg * (Bw @ coef)
    yf = np.full(wl_full.size, np.nan); yf[keep] = y
    A, Bp = C.problems(k, yf); xa, va, xb, vb = C.fit_pair(A, Bp, zlib.crc32(repr((k, "nulldiag", cond)).encode()))
    return dict(k=k, cond=cond, dQ=float(vb - va), rms01=float(A.summary(xa)["rms"]), rms11=float(Bp.summary(xb)["rms"]))


if __name__ == "__main__":
    seed = int(sys.argv[1]); nw = int(os.environ.get("NW", os.cpu_count())); init(); Bk = S3.blocks()
    fn = f"{OUT}/nulldiag_seed{seed}.csv"; done = set()
    if os.path.exists(fn): d0 = pd.read_csv(fn); done = set(zip(d0.k, d0.cond))
    order = sorted(Bk.items(), key=lambda t: t[0].startswith("e6"))  # e6 windows last
    jobs = []
    for p, b in order:
        bi = sorted(Bk).index(p); Fd = S3.field(seed, b, bi)
        rs = np.random.default_rng([seed, bi, 777]).choice(len(b), min(NPX, len(b)), replace=False)
        ii = b.i.values; re = np.random.default_rng([seed, bi, 4242])  # line-correlated unit coefficients, 10 PCs
        hl = re.standard_normal((S3.NL, 10)); hl = (hl - hl.mean(0)) / hl.std(0)
        G = np.sqrt(S3.RHO) * hl[ii] + np.sqrt(1 - S3.RHO) * re.standard_normal((len(b), 10))
        for r in rs:
            k = int(b.k.iloc[r])
            for cnd in CONDS:
                if (k, cnd) in done: continue
                jobs.append((k, cnd, (Fd["v"][r], Fd["c"][r], Fd["Di"][r], Fd["Dn"][r], Fd["T"][r], Fd["s"][r], Fd["a0"][r], Fd["a1"][r], G[r], Fd["eps"][r])))
    meta = {int(b.k.iloc[r]): p for p, b in Bk.items() for r in range(len(b))}
    with ProcessPoolExecutor(nw, initializer=init) as ex:
        for fu in as_completed([ex.submit(work, jb) for jb in jobs]):
            d = fu.result(); d["product"] = meta[d["k"]]; pd.DataFrame([d]).to_csv(fn, mode="a", header=not os.path.exists(fn), index=False)
    print("nulldiag done", seed, flush=True)
