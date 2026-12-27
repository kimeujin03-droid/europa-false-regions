"""Error-amplitude sensitivity: SAO-free line-error fields of one seed with the error-basis coefficients scaled by alpha.
NPX random pixels per window; records dQ and M01 residual RMS (r/sigma) for comparison with real stage-2 values.
    python3 stage3_alpha.py SEED    env NW, NPX (default 100), ALPHAS (default 1,2,4,8)"""
import os, sys, zlib, json, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage3_p1 as S3
C, M = S3.C, S3.M
OUT = C.B + "/outputs/stage3_alpha"; os.makedirs(OUT, exist_ok=True)
ALPHAS = tuple(float(a) for a in os.environ.get("ALPHAS", "1,2,4,8").split(",")); NPX = int(os.environ.get("NPX", 100))


def work(job):
    k, alpha, (vbg, cc, Di, Dn, T, s, a0, a1, coef, eps) = job
    A0, _ = C.problems(k); wl_full = C.S["wl"][k].astype(float); keep = wl_full >= M.BAND_MIN
    Bw = np.stack([np.interp(A0.wl, S3.MID, S3.BAS[:, q], left=0, right=0) for q in range(S3.NPC3)], 1); r = C.GEO.iloc[k]
    w = np.r_[vbg[0], 0.0, vbg[1:]][None]
    R = M.reflectance(w, S3.PARTS, np.array([T]), np.array([Di]), np.array([Dn]), np.array([cc]), r.inc, r.emi, A0.ls)
    y = s * (R @ A0.M.T)[0] + a0 + a1 * A0.x + A0.sg * eps[:A0.wl.size] + alpha * A0.sg * (Bw @ coef)
    yf = np.full(wl_full.size, np.nan); yf[keep] = y
    A, Bp = C.problems(k, yf); xa, va, xb, vb = C.fit_pair(A, Bp, zlib.crc32(repr((k, "alpha", alpha)).encode()))
    return dict(k=k, alpha=alpha, dQ=float(vb - va), rms01=float(A.summary(xa)["rms"]), rms11=float(Bp.summary(xb)["rms"]))


if __name__ == "__main__":
    seed = int(sys.argv[1]); nw = int(os.environ.get("NW", os.cpu_count())); S3.init(); Bk = S3.blocks()
    fn = f"{OUT}/alpha_seed{seed}.csv"; done = set()
    if os.path.exists(fn): d0 = pd.read_csv(fn); done = set(zip(d0.k, d0.alpha))
    jobs = []
    for bi, (p, b) in enumerate(sorted(Bk.items())):
        Fd = S3.field(seed, b, bi); rs = np.random.default_rng([seed, bi, 777]).choice(len(b), min(NPX, len(b)), replace=False)
        for r in rs:
            k = int(b.k.iloc[r])
            for a in ALPHAS:
                if (k, a) in done: continue
                jobs.append((k, a, (Fd["v"][r], Fd["c"][r], Fd["Di"][r], Fd["Dn"][r], Fd["T"][r], Fd["s"][r], Fd["a0"][r], Fd["a1"][r], Fd["coef"]["line"][r], Fd["eps"][r])))
    meta = {int(b.k.iloc[r]): p for p, b in Bk.items() for r in range(len(b))}
    with ProcessPoolExecutor(nw, initializer=S3.init) as ex:
        for fu in as_completed([ex.submit(work, jb) for jb in jobs]):
            d = fu.result(); d["product"] = meta[d["k"]]; pd.DataFrame([d]).to_csv(fn, mode="a", header=not os.path.exists(fn), index=False)
    print("alpha done", seed, flush=True)
