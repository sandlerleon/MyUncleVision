# -*- coding: utf-8 -*-
"""E1: numerical verification of the contextual detectability law (Theorem 1) on lattices and irregular graphs.

For each condition, Gaussian fields with a known covariance are simulated, a region is deranged (its embeddings permuted without fixed points), and the measured AUROC of the
contrast statistic S_i = ||x_i - mean_{N(i)} x_j||^2 (anomalous vs normal sites) is compared with the prediction mean F_{d,d}(v_a / v_n) computed from the covariance and the
realised permutation alone.

    python -m myuncle_vision.dmkd_e1 [quick]
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

from . import dmkd_theory as TH

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")


# ------------------------------------------------------------------ lattice (torus) with exact discrete covariance
def lattice_cov_table(n, ell):
    """exact covariance (per displacement, torus) of white noise filtered by ndi.gaussian_filter(sigma=ell, mode='wrap') and scaled to unit variance"""
    imp = np.zeros((n, n))
    imp[0, 0] = 1.0
    if ell > 0:
        h = ndi.gaussian_filter(imp, ell, mode="wrap")
    else:
        h = imp
    H = np.fft.fft2(h)
    c = np.real(np.fft.ifft2(np.abs(H) ** 2))
    return c / c[0, 0], 1.0 / np.sqrt(np.real(np.fft.ifft2(np.abs(H) ** 2))[0, 0])


def lattice_graph(n, nb=8):
    idx = np.arange(n * n).reshape(n, n)
    offs = [(0, 1), (1, 0), (0, -1), (-1, 0)] + ([(1, 1), (1, -1), (-1, 1), (-1, -1)] if nb == 8 else [])
    nbrs = []
    for y in range(n):
        for x in range(n):
            nbrs.append(np.array([idx[(y + dy) % n, (x + dx) % n] for dy, dx in offs]))
    return nbrs


def lattice_job(args):
    n, d, ell, nug, L, nb, seeds = args
    tab, scale = lattice_cov_table(n, ell)
    yy, xx = np.divmod(np.arange(n * n), n)

    def cov(a, b):
        return tab[(yy[a] - yy[b]) % n, (xx[a] - xx[b]) % n]
    nbrs = lattice_graph(n, nb)
    w = [np.full(len(j), 1.0 / len(j)) for j in nbrs]
    meas, pred = [], []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        f = rng.normal(size=(n, n, d))
        if ell > 0:
            f = ndi.gaussian_filter(f, (ell, ell, 0), mode="wrap") * scale
        X = f + rng.normal(0, np.sqrt(nug), (n, n, d))
        X = X.reshape(n * n, d)
        src = np.arange(n * n)
        y0, x0 = rng.integers(0, n, 2)
        reg = np.array([((y0 + a) % n) * n + (x0 + b) % n for a in range(L) for b in range(L)])
        order = rng.permutation(len(reg))
        perm = np.empty(len(reg), int)
        perm[order] = np.roll(order, 1)
        src[reg] = reg[perm]
        Xa = X[src]
        S = np.array([np.sum((Xa[i] - Xa[nbrs[i]].mean(0)) ** 2) for i in range(n * n)])
        lab = np.zeros(n * n, bool)
        lab[reg] = True
        meas.append(roc_auc_score(lab, S))
        v = TH.contrast_variance(src, nbrs, w, cov, nug)
        pred.append(TH.predicted_auroc(v, lab, d, max_pairs=50000, seed=sd))
    return dict(n=n, d=d, ell=ell, nugget=nug, L=L, nb=nb, measured=float(np.mean(meas)), predicted=float(np.mean(pred)),
                measured_sd=float(np.std(meas)), n_lattices=len(seeds))


# ------------------------------------------------------------------ irregular graphs: random geometric graph and kNN graph on a torus point cloud
def graph_job(args):
    kind, N, box, d, ell, nug, M, deg, seeds = args
    meas, pred, degs = [], [], []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        P = rng.uniform(0, box, (N, 2))
        tree = cKDTree(P, boxsize=box)
        if kind == "rgg":
            r = np.sqrt(deg / (np.pi * N / box ** 2))
            lists = tree.query_ball_point(P, r)
            nbrs = [np.array([j for j in l if j != i]) for i, l in enumerate(lists)]
            nbrs = [x if len(x) else np.array([tree.query(P[i], 2)[1][1]]) for i, x in enumerate(nbrs)]
        else:
            _, ii = tree.query(P, deg + 1)
            nbrs = [row[1:] for row in ii]
        degs.append(np.mean([len(x) for x in nbrs]))
        D = P[:, None, :] - P[None, :, :]
        D = (D + box / 2) % box - box / 2
        H = np.hypot(D[..., 0], D[..., 1])
        C = np.exp(-H ** 2 / (4 * ell ** 2)) if ell > 0 else (H == 0).astype(float)
        ev, V = np.linalg.eigh(C)                      # the periodic Gaussian kernel is not exactly positive definite: project onto the PSD cone
        ev = np.clip(ev, 0, None)
        C = (V * ev) @ V.T
        X = (V * np.sqrt(ev)) @ rng.normal(size=(N, d)) + rng.normal(0, np.sqrt(nug), (N, d))

        def cov(a, b):
            return C[a, b]
        c0 = rng.integers(N)
        reg = np.argsort(H[c0])[:M]
        order = rng.permutation(M)
        perm = np.empty(M, int)
        perm[order] = np.roll(order, 1)
        src = np.arange(N)
        src[reg] = reg[perm]
        Xa = X[src]
        S = np.array([np.sum((Xa[i] - Xa[nbrs[i]].mean(0)) ** 2) for i in range(N)])
        lab = np.zeros(N, bool)
        lab[reg] = True
        meas.append(roc_auc_score(lab, S))
        w = [np.full(len(j), 1.0 / len(j)) for j in nbrs]
        v = TH.contrast_variance(src, nbrs, w, cov, nug)
        pred.append(TH.predicted_auroc(v, lab, d, max_pairs=50000, seed=sd))
    return dict(graph=kind, N=N, d=d, ell=ell, nugget=nug, M=M, mean_degree=float(np.mean(degs)), measured=float(np.mean(meas)),
                predicted=float(np.mean(pred)), measured_sd=float(np.std(meas)), n_lattices=len(seeds))


def main(quick=False):
    t0 = time.time()
    nl = 6 if quick else 30
    ells = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
    jobs = []
    # (a) correlation length x dimension, 8-neighbour lattice, 6x6 region, small nugget
    for d in (4, 16, 64):
        for ell in ells:
            jobs.append((32, d, ell, 0.04, 6, 8, list(range(1000, 1000 + nl))))
    # (b) nugget
    for nug in (0.0, 0.25, 1.0):
        for ell in (1.0, 2.0, 4.0):
            jobs.append((32, 16, ell, nug, 6, 8, list(range(2000, 2000 + nl))))
    # (c) region size
    for L in (3, 4, 10, 14):
        for ell in (1.0, 2.0, 4.0):
            jobs.append((32, 16, ell, 0.04, L, 8, list(range(3000, 3000 + nl))))
    # (d) connectivity: 4-neighbour lattice
    for ell in (1.0, 2.0, 4.0):
        jobs.append((32, 16, ell, 0.04, 6, 4, list(range(4000, 4000 + nl))))
    gjobs = []
    for kind in ("rgg", "knn"):
        for ell in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0):
            gjobs.append((kind, 1024, 32.0, 16, ell, 0.04, 36, 8, list(range(5000, 5000 + max(4, nl // 3)))))
    with ProcessPoolExecutor(8) as ex:
        lat = list(ex.map(lattice_job, jobs))
        gra = list(ex.map(graph_job, gjobs))
    allr = lat + gra
    m = np.array([r["measured"] for r in allr])
    p = np.array([r["predicted"] for r in allr])
    out = dict(lattice=lat, graphs=gra, summary=dict(n_conditions=len(allr), mean_abs_error=float(np.mean(np.abs(m - p))), max_abs_error=float(np.max(np.abs(m - p))),
                                                     corr=float(np.corrcoef(m, p)[0, 1]), lambda_crit_090={d: TH.lambda_critical(d) for d in (4, 16, 64, 384)}),
               seconds=time.time() - t0)
    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, "dmkd_e1%s.json" % ("_quick" if quick else "")), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out["summary"], indent=1), "%.0f s" % out["seconds"])
    for r in lat[:30]:
        print("d=%2d ell=%5.2f  meas %.3f pred %.3f" % (r["d"], r["ell"], r["measured"], r["predicted"]))
    for r in gra:
        print(r["graph"], "ell=%.1f deg=%.1f meas %.3f pred %.3f" % (r["ell"], r["mean_degree"], r["measured"], r["predicted"]))


if __name__ == "__main__":
    main(quick=len(sys.argv) > 1 and sys.argv[1] == "quick")
