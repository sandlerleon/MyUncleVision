# -*- coding: utf-8 -*-
"""Post hoc diagnostics for the DMKD manuscript (run after both frozen tests; NOT part of either freeze).

    python -m myuncle_vision.dmkd_posthoc degree     irregular graphs: degree-matched vs unmatched comparisons, raw vs degree-normalised contrast (Theorem 1 limits)
    python -m myuncle_vision.dmkd_posthoc matched    MVTec LOCO AD: fusion rules on the SAME four channels (F, P, C, G), global vs conditional calibration
    python -m myuncle_vision.dmkd_posthoc transfer   MVTec LOCO AD: does the detectability law transfer to DINOv2 embeddings? controlled rearrangements of anomaly-free
                                                     validation images; prediction from training images only (exact first moment, Satterthwaite shape)
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

from . import dmkd_theory as TH

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results")


def _save(obj, name):
    with open(os.path.join(RES, name), "w") as fh:
        json.dump(obj, fh, indent=1, default=float)


# =========================================================================================== (1) degree effects on irregular graphs
def _degree_job(args):
    ell, density, seeds, d, nug, M = args
    box, N = 32.0, 1024
    out = {k: [] for k in ("raw_meas", "raw_pred", "norm_meas", "norm_pred", "deg_anom", "deg_norm")}
    for sd in seeds:
        rng = np.random.default_rng(sd)
        if density in ("uniform", "kmix"):
            P = rng.uniform(0, box, (N, 2))
        else:                                   # density increasing 4-fold along x: anomalies placed in the dense part have more neighbours
            xs = []
            while len(xs) < N:                  # rejection sampling of a density proportional to 1 + 3 x / box
                c = rng.uniform(0, box, 4 * N)
                xs.extend(c[rng.uniform(0, 4, 4 * N) < 1 + 3 * c / box].tolist())
            P = np.c_[np.array(xs[:N]), rng.uniform(0, box, N)]
        tree = cKDTree(P, boxsize=box)
        if density == "kmix":                   # k-nearest-neighbour graph with k = 3 in the left half and k = 12 in the right half; anomaly in the left half
            _, ii = tree.query(P, 13)
            nbrs = [ii[i, 1:4] if P[i, 0] < box / 2 else ii[i, 1:13] for i in range(N)]
        else:
            r = np.sqrt(8 / (np.pi * N / box ** 2))
            lists = tree.query_ball_point(P, r)
            nbrs = [np.array([j for j in l if j != i]) for i, l in enumerate(lists)]
            nbrs = [x if len(x) else np.array([tree.query(P[i], 2)[1][1]]) for i, x in enumerate(nbrs)]
        D = P[:, None, :] - P[None, :, :]
        D = (D + box / 2) % box - box / 2
        H = np.hypot(D[..., 0], D[..., 1])
        C = np.exp(-H ** 2 / (4 * ell ** 2)) if 0 < ell < 1e6 else ((H == 0).astype(float) if ell == 0 else np.ones_like(H))
        ev, V = np.linalg.eigh(C)
        ev = np.clip(ev, 0, None)
        C = (V * ev) @ V.T
        X = (V * np.sqrt(ev)) @ rng.normal(size=(N, d)) + rng.normal(0, np.sqrt(nug), (N, d))
        # anomaly region: the M nearest points to a centre in the densest strip (or anywhere, for uniform density)
        c0 = int(rng.integers(N)) if density == "uniform" else (int(np.argmax(P[:, 0])) if density == "gradient-dense" else int(np.argmin(np.hypot(P[:, 0] - box / 4, P[:, 1] - box / 2))))
        reg = np.argsort(H[c0])[:M]
        order = rng.permutation(M)
        perm = np.empty(M, int)
        perm[order] = np.roll(order, 1)
        src = np.arange(N)
        src[reg] = reg[perm]
        Xa = X[src]
        S = np.array([np.sum((Xa[i] - Xa[nbrs[i]].mean(0)) ** 2) for i in range(N)])
        g = np.array([1 + 1.0 / len(nb) for nb in nbrs])           # 1 + sum_j w_ij^2 for uniform weights
        lab = np.zeros(N, bool)
        lab[reg] = True
        w = [np.full(len(j), 1.0 / len(j)) for j in nbrs]
        v = TH.contrast_variance(src, nbrs, w, lambda a, b: C[a, b], nug)
        out["raw_meas"].append(roc_auc_score(lab, S))
        out["raw_pred"].append(TH.predicted_auroc(v, lab, d, 50000, sd))
        out["norm_meas"].append(roc_auc_score(lab, S / g))
        out["norm_pred"].append(TH.predicted_auroc(v / g, lab, d, 50000, sd))
        out["deg_anom"].append(np.mean([len(nbrs[i]) for i in reg]))
        out["deg_norm"].append(np.mean([len(nbrs[i]) for i in np.where(~lab)[0]]))
    return dict(ell=ell, density=density, **{k: float(np.mean(v)) for k, v in out.items()}, n_graphs=len(seeds))


def degree():
    jobs = []
    for density in ("uniform", "gradient-dense", "kmix"):
        for ell in (0.0, 1.5, 1e9):
            jobs.append((ell, density, list(range(9000, 9020)), 16, 0.04, 36))
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(_degree_job, jobs))
    for r in rows:
        r["ell"] = "white" if r["ell"] == 0 else ("constant" if r["ell"] > 1e6 else r["ell"])
        print(r)
    _save(dict(rows=rows, note="random geometric graphs (N=1024, mean degree 8, d=16, nugget 0.04, deranged region of 36 nodes); 'gradient-*' = node density rising 4-fold along x, region in the dense part; 'kmix' = kNN graph with k = 3 (left half, where the region lies) and k = 12 (right half); raw = S_i, norm = S_i / (1 + sum_j w_ij^2)"), "dmkd_posthoc_degree.json")


# =========================================================================================== (2) matched-channel fusion on LOCO
def matched():
    from . import dmkd_loco as L
    cfg = json.load(open(os.path.join(RES, "dmkd_loco_frozen.json")))["config"]
    per = {}
    for cat in L.CATS:
        t0 = time.time()
        meta, tr, va = L.load(cat)
        rng = np.random.default_rng(cfg["seed"])
        vch, cals = L.calibrate(meta, tr, va, cfg, rng)
        te = np.load(os.path.join(L.CACHE, "%s_test.npy" % cat)).astype(np.float32)
        types = np.array(meta["test_types"])
        tch = L.channels(te, tr, np.arange(len(tr)), cfg, rng)

        def img_stats(ch, mode):
            n = ch["F"].shape[0]
            s = {k: -np.log(cals[k][mode].p(ch[k]).reshape(n, -1).min(1)) for k in ("F", "P", "C")}
            s["G"] = np.asarray(ch["G"], float)
            return s
        out = {}
        for mode in ("global", "conditional"):
            vs, ts = img_stats(vch, mode), img_stats(tch, mode)
            cal = {k: L.TailCal(vs[k], cfg["tail_fraction"]) for k in vs}
            Pt = np.stack([cal[k].p(ts[k]) for k in ("F", "P", "C", "G")])
            # max of empirical validation ranks (no tail extension): the plain max-rank rule
            ranks = np.stack([np.searchsorted(np.sort(vs[k]), ts[k], side="right") / len(vs[k]) for k in ("F", "P", "C", "G")])
            out["max-rank F,P,C,G %s" % mode] = ranks.max(0) + 1e-9 * (-np.log(Pt.min(0)))   # tie-break by min-p
            out["min-p F,P,C,G %s" % mode] = -np.log(Pt.min(0))
            out["Fisher F,P,C,G %s" % mode] = (-2 * np.log(Pt)).sum(0)
            out["Cauchy F,P,C,G %s" % mode] = np.tan((0.5 - np.clip(Pt, 1e-15, 1 - 1e-15)) * np.pi).mean(0)
        good = types == "good"
        res = {}
        for nm, s in out.items():
            r = {ty: float(roc_auc_score(types[good | (types == ty)] == ty, s[good | (types == ty)])) for ty in ("logical_anomalies", "structural_anomalies")}
            r["worst"] = min(r.values())
            res[nm] = r
        per[cat] = dict(image_auroc=res, scores={k: v.tolist() for k, v in out.items()}, types=types.tolist())
        print(cat, {k: round(v["worst"], 3) for k, v in res.items()}, "%.0f s" % (time.time() - t0), flush=True)
    frozen = json.load(open(os.path.join(RES, "dmkd_loco_test.json")))
    methods = list(per[L.CATS[0]]["image_auroc"].keys())
    mean = {m: {k: float(np.mean([per[c]["image_auroc"][m][k] for c in L.CATS])) for k in ("logical_anomalies", "structural_anomalies", "worst")} for m in methods}
    comps = {}
    for m in methods:
        est, ds = [], []
        for i, c in enumerate(L.CATS):
            e, d = L.boot_worst(per[c]["types"], frozen["per_category"][c]["scores"]["DACF"], per[c]["scores"][m], seed=i)
            est.append(e)
            ds.append(d)
        ds = np.mean(np.array(ds), 0)
        comps[m] = [float(np.mean(est)), [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]]
    _save(dict(note="post hoc, after freeze 2; same channels as DACF (F, P, C patch statistics aggregated per image, and G); DACF scores from the frozen test",
               mean=mean, dacf_minus=comps, per_category=per), "dmkd_posthoc_matched.json")
    for m, v in sorted(mean.items(), key=lambda x: -x[1]["worst"]):
        print("%-34s logical %.3f structural %.3f worst %.3f   DACF minus %+.3f [%+.3f, %+.3f]" % (m, v["logical_anomalies"], v["structural_anomalies"], v["worst"], comps[m][0], *comps[m][1]))


# =========================================================================================== (3) transfer of the detectability law to DINOv2 embeddings
def _nbrs8(H, W):
    idx = np.arange(H * W).reshape(H, W)
    out = []
    for y in range(H):
        for x in range(W):
            nb = [idx[y + dy, x + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy or dx) and 0 <= y + dy < H and 0 <= x + dx < W]
            out.append(np.array(nb))
    return out


def _expected_S(src, nbrs, M):
    """exact E||x_src(i) - mean_j x_src(j)||^2 from the uncentred second moments M(a, b) = E<x_a, x_b> (no Gaussian assumption)"""
    e = np.empty(len(src))
    for i in range(len(src)):
        si, sj = src[i], src[nbrs[i]]
        w = 1.0 / len(sj)
        e[i] = M[si, si] - 2 * w * M[si, sj].sum() + w * w * M[np.ix_(sj, sj)].sum()
    return e


def transfer():
    from . import dmkd_loco as L
    out = {}
    for cat in L.CATS:
        meta, tr, va = L.load(cat)
        n, H, W, d = tr.shape
        X = tr.reshape(n, H * W, d)
        M = np.einsum("nad,nbd->ab", X, X, optimize=True) / n              # E<x_a, x_b> over training images, per pair of positions
        nbrs = _nbrs8(H, W)
        # shape: Satterthwaite effective dimension of the contrast vectors of training images
        sub = X[:: max(1, n // 60)]
        cvec = np.concatenate([np.stack([x[i] - x[nbrs[i]].mean(0) for i in range(0, H * W, 7)]) for x in sub])
        cv = np.cov(cvec.T)
        deff = TH.d_eff(cv)
        rng = np.random.default_rng(0)
        res = {}
        for kind in ("local derangement 6x6", "exchange of two 6x6 blocks"):
            meas, pred = [], []
            for img in range(len(va)):
                src = np.arange(H * W)
                y0, x0 = rng.integers(1, H - 7), rng.integers(1, W - 7)
                blk = np.array([(y0 + a) * W + x0 + b for a in range(6) for b in range(6)])
                lab = np.zeros(H * W, bool)
                if kind.startswith("local"):
                    order = rng.permutation(36)
                    perm = np.empty(36, int)
                    perm[order] = np.roll(order, 1)
                    src[blk] = blk[perm]
                    lab[blk] = True
                else:
                    for _ in range(200):
                        y1, x1 = rng.integers(1, H - 7), rng.integers(1, W - 7)
                        if max(abs(y1 - y0), abs(x1 - x0)) >= 10:
                            break
                    blk2 = np.array([(y1 + a) * W + x1 + b for a in range(6) for b in range(6)])
                    src[blk], src[blk2] = blk2, blk
                    lab[blk] = lab[blk2] = True
                x = va[img].reshape(H * W, d)[src]
                S = np.array([np.sum((x[i] - x[nbrs[i]].mean(0)) ** 2) for i in range(H * W)])
                meas.append(roc_auc_score(lab, S))
                e = _expected_S(src, nbrs, M)
                a, b = rng.choice(e[lab], 20000), rng.choice(e[~lab], 20000)
                pred.append(float(np.mean(stats.f.cdf(a / b, deff, deff))))
            res[kind] = dict(measured=float(np.mean(meas)), predicted=float(np.mean(pred)), measured_sd=float(np.std(meas)), n_images=len(va))
        out[cat] = dict(d_eff=deff, **res)
        print(cat, "d_eff %.1f" % deff, {k: (round(v["measured"], 3), round(v["predicted"], 3)) for k, v in res.items()}, flush=True)
    m = np.array([[v[k]["measured"], v[k]["predicted"]] for v in out.values() for k in ("local derangement 6x6", "exchange of two 6x6 blocks")])
    out["summary"] = dict(mean_abs_error=float(np.mean(np.abs(m[:, 0] - m[:, 1]))), max_abs_error=float(np.max(np.abs(m[:, 0] - m[:, 1]))),
                          note="prediction from training images only: exact expectation of the contrast from uncentred second moments, F-law shape with the Satterthwaite effective dimension; measured on validation images with controlled rearrangements")
    _save(out, "dmkd_posthoc_transfer.json")
    print(out["summary"])


if __name__ == "__main__":
    {"degree": degree, "matched": matched, "transfer": transfer}[sys.argv[1]]()
