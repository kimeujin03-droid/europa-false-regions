"""Stage 2 (and error basis input): M01 and M11 MAP fits of every screened tube pixel.
Writes outputs/stage2/{product}.csv: per pixel dQ, both MAP states, residual RMS, and r/sigma binned in 0.02 um (1.30-2.50 um)
for M01 (z01_*) and M11 (z11_*). Resumable (appends per pixel).   python3 stage2_p1.py [PRODUCTS]   env NW"""
import os, sys, time, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1common as C
OUT = C.B + "/outputs/stage2"; os.makedirs(OUT, exist_ok=True)


def work(k):
    t = time.time(); A, Bp = C.problems(k); xa, va, xb, vb = C.fit_pair(A, Bp, k)
    a, b = A.summary(xa), Bp.summary(xb)
    d = dict(k=k, product=C.S["product"][k], line=int(C.S["line"][k]), sample=int(C.S["sample"][k]), dQ=vb - va, lp01=va, lp11=vb)
    d.update({f"{q}01": a[q] for q in ("T", "Dice", "Dnic", "c", "s", "a0", "a1", "rms", "f_salt")})
    d.update({f"{q}11": b[q] for q in ("T", "Dice", "Dnic", "c", "s", "a0", "a1", "rms", "f_salt", "w_sao")})
    d.update({f"w01_{p}": v for p, v in zip(A.parts, A.unpack(xa)["w"][0])})
    d.update({f"w11_{p}": v for p, v in zip(Bp.parts, Bp.unpack(xb)["w"][0])})
    d.update({f"z01_{i}": v for i, v in enumerate(C.binz(A, xa))}); d.update({f"z11_{i}": v for i, v in enumerate(C.binz(Bp, xb))})
    d["sec"] = time.time() - t; return d


if __name__ == "__main__":
    prods = sys.argv[1].split(",") if len(sys.argv) > 1 else list(dict.fromkeys(C.S["product"]))
    nw = int(os.environ.get("NW", os.cpu_count()))
    KL = set(np.load(os.environ["KLIST"]).tolist()) if os.environ.get("KLIST") else None
    with ProcessPoolExecutor(nw) as ex:
        for p in prods:
            fn = f"{OUT}/{p}.csv"; ks = np.flatnonzero(C.S["product"] == p)
            done = set(pd.read_csv(fn).k) if os.path.exists(fn) else set(); ks = [int(k) for k in ks if k not in done and (KL is None or k in KL)]
            for d in ex.map(work, ks, chunksize=2):
                pd.DataFrame([d]).to_csv(fn, mode="a", header=not os.path.exists(fn), index=False)
            print("stage2", p, "done", flush=True)
