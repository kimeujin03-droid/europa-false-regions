"""Disc-size injection (one disc per field): line-direction error, f = 0.10, disc areas SIZES px, same fields as stage3_p1
(the SAO-free line field of each test seed is reused; only disc pixels are refit). Output outputs/stage3_disc/disc_seed{S}_{product}.csv
    python3 stage3_disc.py SEED[,SEED...]    env NW"""
import os, sys, json, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage3_p1 as S3
OUT = S3.C.B + "/outputs/stage3_disc"; os.makedirs(OUT, exist_ok=True)
SIZES = (24, 48, 72, 96, 144); F = 0.10; NL, NS = S3.NL, S3.NS


def disc(seed, bi, b, A):
    rng = np.random.default_rng([seed, bi, 1000 + A]); r = np.sqrt(A / np.pi)
    ii, jj = b.i.values.astype(float), b.j.values.astype(float)
    for _ in range(200):
        c = (rng.uniform(r, NL - 1 - r), rng.uniform(r, NS - 1 - r)); d = (ii - c[0])**2 + (jj - c[1])**2
        sel = np.argsort(d)[:A]
        if d[sel].max() <= (r + 1.5)**2: m = np.zeros(len(b), bool); m[sel] = True; return m
    raise RuntimeError("no disc")


if __name__ == "__main__":
    seeds = [int(x) for x in sys.argv[1].split(",")]; nw = int(os.environ.get("NW", os.cpu_count()))
    S3.init(); Bk = S3.blocks()
    with ProcessPoolExecutor(nw, initializer=S3.init) as ex:
        for seed in seeds:
            for bi, (p, b) in enumerate(sorted(Bk.items())):
                fn = f"{OUT}/disc_seed{seed}_{p}.csv"
                if os.path.exists(fn): continue
                Fd = S3.field(seed, b, bi); masks = {A: disc(seed, bi, b, A) for A in SIZES}; jobs = []
                for r in range(len(b)):
                    gens = [(("line", f"d{A}", F), (Fd["v"][r], F, Fd["c"][r], Fd["Di"][r], Fd["Dn"][r], Fd["T"][r], Fd["s"][r], Fd["a0"][r],
                                                    Fd["a1"][r], Fd["coef"]["line"][r], Fd["eps"][r])) for A in SIZES if masks[A][r]]
                    if gens: jobs.append((int(b.k.iloc[r]), gens))
                part = fn + ".part.jsonl"; done = {}
                if os.path.exists(part):
                    for ln in open(part):
                        try: d = json.loads(ln); done[d["k"]] = [(tuple(a), q) for a, q in d["out"]]
                        except Exception: pass
                with open(part, "a") as fh:
                    for fu in as_completed([ex.submit(S3.work, jb) for jb in jobs if jb[0] not in done]):
                        k, out = fu.result(); done[k] = out; fh.write(json.dumps({"k": k, "out": [[list(a), q] for a, q in out]}) + "\n"); fh.flush()
                kk = b.k.values; rows = []
                for A in SIZES:
                    for r in np.flatnonzero(masks[A]):
                        q = [x for (c, pt, f), x in done[int(kk[r])] if pt == f"d{A}"][0]
                        rows.append(dict(product=p, seed=seed, size=A, k=int(kk[r]), i=int(b.i.iloc[r]), j=int(b.j.iloc[r]), dQ=q))
                pd.DataFrame(rows).to_csv(fn + ".tmp", index=False); os.replace(fn + ".tmp", fn); os.remove(part)
                print("disc seed", seed, p, len(rows), flush=True)
