"""Error basis for stage3_p1.py: M11 standardized residuals of 3000 real pixels (seed 20261201, as basis_v2.py), binned
0.02 um over 1.30-2.50 um (from stage2_p1.py outputs); PCA over bins covered in >= 90% of spectra.
    python3 basis_p1.py        (first: KLIST=data/basis_sel.npy python3 stage2_p1.py)"""
import os, sys, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
B = os.environ.get("P1PKG", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
if __name__ == "__main__":
    sel = np.load(B + "/data/basis_sel.npy")
    d = pd.concat([pd.read_csv(f) for f in glob.glob(B + "/outputs/stage2/*.csv")]).drop_duplicates("k").set_index("k")
    Z = d.loc[sel, [c for c in d.columns if c.startswith("z11_")]].values
    cov = np.isfinite(Z).mean(0) >= 0.9; Zs = Z[:, cov]; Zc = np.where(np.isfinite(Zs), Zs, np.nanmean(Zs, 0)); Zc = Zc - Zc.mean(0)
    U, s, Vt = np.linalg.svd(Zc, full_matrices=False); Bm = np.zeros((Z.shape[1], 10)); Bm[cov] = Vt[:10].T; ev = s**2 / len(Zc)
    np.savez(B + "/data/basis_p1.npz", B=Bm, ev=ev, Z=Z, sel=sel); print("ev", ev[:5].round(3), "Lam", np.maximum(ev[:3] - 1, 0).round(3))
