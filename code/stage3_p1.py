"""Stage 3 with the Paper 1 model.  Same windows, masks, error conditions (indep, spatial, line; RHO 0.5), SAO areas and
fractions as stage3_v2.py; generator and score both use the Paper 1 model (p1common).
Generator (GEN=prior): background = softmax of 7 GRFs (corr. 8 px) over ice + 6 salts (no SAO); crystalline fraction
c = Phi(GRF) ~ U(0,1); ln D_ice = ln 200 + GRF, ln D_nic = ln 50 + GRF (Paper 1 priors); T = per-pixel quantile Phi(GRF) of
the pixel's Paper 1 thermal-model samples; s, a0, a1 and t4 noise as stage3_v2.py.
Error basis: leading 3 PCs of real M11 standardized residuals (basis_p1.npz), Lam_k = eigenvalue_k - 1.
SAO injection: w = [(1 - f) v_ice, f, (1 - f) v_salts].
Output outputs/stage3/scores_seed{S}_{product}.csv (one file per seed x window; resumable).
    python3 stage3_p1.py SEED[,SEED...]      env NW, BLOCKS (window indices 0-10)"""
import os, sys, zlib, numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import norm
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1common as C
M = C.M
OUT = C.B + "/outputs/stage3"; os.makedirs(OUT, exist_ok=True)
NL, NS, AREA, RHO, NPC3 = 40, 20, 0.12, 0.5, 3
FR = (0.05, 0.10, 0.20); CONDS = ("indep", "spatial", "line")
EXCL = {"e4e003ti", "17e010ti", "15e015ti", "17e009ti"}
PARTS = M.PARTS["H1"]  # ice, sao, 6 salts
BAS = LAM = MID = None


def blocks():
    px = pd.read_csv(C.B + "/data/pixels.csv"); reg = pd.read_csv(C.B + "/data/pixels_registered_v3.csv")  # v3 registration positions
    px["k"] = np.arange(len(px)); reg = reg.merge(px[["product", "line", "sample", "k"]], on=["product", "line", "sample"])
    out = {}
    for p, g in reg.groupby("product"):
        if p in EXCL: continue
        g = g[np.isfinite(g.ssi_mean)]; L = int(g.line.max()) + 1; Mk = np.zeros((L, NS), bool); Mk[g.line, g["sample"]] = True
        c = np.convolve(Mk.sum(1), np.ones(NL), "valid"); cand = np.flatnonzero(c == c.max()); l0 = int(cand[np.argmin(np.abs(cand + NL / 2 - L / 2))])
        b = g[(g.line >= l0) & (g.line < l0 + NL)].copy(); b["i"] = b.line - l0; b["j"] = b["sample"]; out[p] = b.reset_index(drop=True)
    return out


def grf(rng, ell, shape=(NL, NS)):
    z = gaussian_filter(rng.standard_normal(shape), ell, mode="reflect"); return (z - z.mean()) / z.std()


def field(seed, b, bi):
    rc, rn, re, rm = (np.random.default_rng([seed, bi, s]) for s in range(4))
    ii, jj = b.i.values, b.j.values
    Z = np.stack([grf(rc, 8) for _ in range(7)], -1); v = np.exp(Z) / np.exp(Z).sum(-1, keepdims=True)
    c = norm.cdf(grf(rc, 8)); Di = np.exp(np.log(200.0) + grf(rc, 8)); Dn = np.exp(np.log(50.0) + grf(rc, 8)); uT = norm.cdf(grf(rc, 8))
    T = np.array([np.quantile(C.TS[k], u) for k, u in zip(b.k.values, uT[ii, jj])])
    s, a0, a1 = np.exp(0.10 * grf(rn, 5)), 0.01 * grf(rn, 5), 0.005 * grf(rn, 5)
    lam = np.sqrt(LAM); z = (b.ssi_mean.values - b.ssi_mean.mean()) / b.ssi_mean.std()
    coef = {"indep": re.standard_normal((len(b), NPC3)) * lam}
    G = np.stack([grf(re, 4) for _ in range(NPC3)], -1)[ii, jj]; coef["spatial"] = (G - G.mean(0)) / G.std(0) * lam
    hl = re.standard_normal((NL, NPC3)); hl = (hl - hl.mean(0)) / hl.std(0)
    coef["line"] = (np.sqrt(RHO) * hl[ii] + np.sqrt(1 - RHO) * re.standard_normal((len(b), NPC3))) * lam
    eps = rn.standard_t(4, (len(b), 400))
    n = int(round(AREA * len(b))); S_ = np.full((NL, NS), np.nan); S_[ii, jj] = z
    sm = gaussian_filter(np.where(np.isfinite(S_), S_, 0), 1) / np.maximum(gaussian_filter(np.isfinite(S_).astype(float), 1), 1e-9)
    mt = np.zeros(len(b), bool); mt[np.argsort(sm[ii, jj])[:n]] = True
    md = np.zeros(len(b), bool); yy, xx = ii.astype(float), jj.astype(float)
    for r in np.arange(1.0, 15, 0.1):
        c1, c2 = (rm.integers(5, NL - 5), rm.integers(3, NS - 3)), (rm.integers(5, NL - 5), rm.integers(3, NS - 3))
        m = ((yy - c1[0])**2 + (xx - c1[1])**2 <= r * r) | ((yy - c2[0])**2 + (xx - c2[1])**2 <= r * r)
        if m.sum() >= n: md = m; break
    return dict(v=v[ii, jj], c=c[ii, jj], Di=Di[ii, jj], Dn=Dn[ii, jj], T=T, s=s[ii, jj], a0=a0[ii, jj], a1=a1[ii, jj],
                coef=coef, eps=eps, masks={"terrain": mt, "discs": md})


def init():
    global BAS, LAM, MID
    bz = np.load(C.B + "/data/basis_p1.npz"); BAS = bz["B"][:, :NPC3]; LAM = np.maximum(bz["ev"][:NPC3] - 1, 0)
    MID = (C.EDGES[1:] + C.EDGES[:-1]) / 2


def work(job):
    k, gens = job; A0, _ = C.problems(k); wl_full = C.S["wl"][k].astype(float); keep = wl_full >= M.BAND_MIN
    Bw = np.stack([np.interp(A0.wl, MID, BAS[:, q], left=0, right=0) for q in range(NPC3)], 1)
    r = C.GEO.iloc[k]; out = []
    for key, (vbg, f, cc, Di, Dn, T, s, a0, a1, coef, eps) in gens:
        w = np.r_[(1 - f) * vbg[0], f, (1 - f) * vbg[1:]][None]
        R = M.reflectance(w, PARTS, np.array([T]), np.array([Di]), np.array([Dn]), np.array([cc]), r.inc, r.emi, A0.ls)
        y = s * (R @ A0.M.T)[0] + a0 + a1 * A0.x + A0.sg * eps[:A0.wl.size] + A0.sg * (Bw @ coef)
        yf = np.full(wl_full.size, np.nan); yf[keep] = y
        A, Bp = C.problems(k, yf); xa, va, xb, vb = C.fit_pair(A, Bp, zlib.crc32(repr((k,) + key).encode()))
        out.append((key, float(vb - va)))
    return k, out


if __name__ == "__main__":
    seeds = [int(x) for x in sys.argv[1].split(",")]; nw = int(os.environ.get("NW", os.cpu_count()))
    BLK = set(int(x) for x in os.environ["BLOCKS"].split(",")) if os.environ.get("BLOCKS") else None
    init(); Bk = blocks()
    with ProcessPoolExecutor(nw, initializer=init) as ex:
        for seed in seeds:
            for bi, (p, b) in enumerate(sorted(Bk.items())):
                if BLK is not None and bi not in BLK: continue
                fn = f"{OUT}/scores_seed{seed}_{p}.csv"
                if os.path.exists(fn): continue
                Fd = field(seed, b, bi); jobs, meta = [], []
                for r in range(len(b)):
                    k = int(b.k.iloc[r]); gens = []
                    for cnd in CONDS:
                        base = (Fd["c"][r], Fd["Di"][r], Fd["Dn"][r], Fd["T"][r], Fd["s"][r], Fd["a0"][r], Fd["a1"][r], Fd["coef"][cnd][r], Fd["eps"][r])
                        gens.append(((cnd, "none", 0.0), (Fd["v"][r], 0.0) + base))
                        for mp_, Mk in Fd["masks"].items():
                            if Mk[r]: gens += [((cnd, mp_, f), (Fd["v"][r], f) + base) for f in FR]
                    jobs.append((k, gens)); meta.append(dict(product=p, k=k, i=int(b.i.iloc[r]), j=int(b.j.iloc[r]), ssi=float(b.ssi_mean.iloc[r]),
                                                             m_terrain=bool(Fd["masks"]["terrain"][r]), m_discs=bool(Fd["masks"]["discs"][r])))
                part = fn + ".part.jsonl"; done = {}
                if os.path.exists(part):
                    for ln in open(part):
                        try: d = json.loads(ln); done[d["k"]] = [(tuple(a), q) for a, q in d["out"]]
                        except Exception: pass
                todo = [jb for jb in jobs if jb[0] not in done]
                with open(part, "a") as fh:
                    for fu in as_completed([ex.submit(work, jb) for jb in todo]):
                        k, out = fu.result(); done[k] = out
                        fh.write(json.dumps({"k": k, "out": [[list(a), q] for a, q in out]}) + "\n"); fh.flush()
                res = [(k, done[k]) for k, _ in jobs]
                rows = [dict(m, cond=c, pattern=pt, f=f, dQ=q) for m, (k, out) in zip(meta, res) for (c, pt, f), q in out]
                pd.DataFrame(rows).to_csv(fn + ".tmp", index=False); os.replace(fn + ".tmp", fn); os.remove(part)
                print("seed", seed, p, len(rows), flush=True)
