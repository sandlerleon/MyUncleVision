# -*- coding: utf-8 -*-
"""DMKD study, real-data part: MVTec LOCO AD (logical and structural anomalies) on cached DINOv2 ViT-S/14 patch embeddings.

Everything below is fixed a priori and frozen (freeze 2) before any test image is scored; only training and validation images (anomaly-free) are used before the freeze.

Channels (patch maps, higher = more anomalous)
    F  feature rarity       1 - max cosine similarity to a global bank (random 10% of the training patches; position-free, PatchCore-like without coreset)
    P  positional context   1 - max cosine similarity to the training patches within Chebyshev radius 2 of the same grid position (an ordinary embedding in an
                            unusual place scores high: the contextual channel of the taxonomy for aligned images)
    C  contrast             || u_i - mean_{N8} u_j ||  (spatial outlier statistic)
    O  orientation          as in dmkd_core (reported as an ablation, not in the declared fusion: LOCO contains no orientation anomalies)
    G  global composition   1 - max cosine similarity of the image's mean patch embedding to those of the training images (image level)
Calibration.  The banks are built from the training images; the anomaly-free validation images of the data set, scored against the full banks exactly as
test images are, calibrate every channel (a cross-fitted calibration on the training images was tried first on anomaly-free data and rejected: validation images score
systematically higher than cross-fitted training images, so it under-calibrated alarms).  Patch p-values are 'conditional' on the position stratum (4 x 4 blocks of grid positions: robust standardisation within the stratum, then the pooled
empirical tail) or 'global'; empirical p-values are extended beyond the calibration range by an exponential tail fitted to the top 10%.
DACF image score.  t = min over patches and the patch channels (F, P, C) of the conditional p-values; its image-level p-value and that of G (both calibrated on the
validation images) are combined by their minimum, the null of which is estimated on the validation images (dependence-aware).
Metrics.  Image AUROC of logical and of structural anomalies against good test images, worst type = the smaller; patch-level AUROC within ground-truth masks.

    python -m myuncle_vision.dmkd_loco check | freeze | test
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

from . import dmkd_core as C

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
CACHE = os.path.join(os.path.dirname(os.path.dirname(ROOT)), "loco_cache")
CATS = ["breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"]
CFG = dict(bank_fraction=0.10, pos_radius=2, stratum=4, tail_fraction=0.10, o_rin=3, o_rout=7, seed=0)
PATCH_CH = ["F", "P", "C"]


# ------------------------------------------------------------------ tail-extended empirical p-values
class TailCal:
    def __init__(self, ref, tail_fraction=0.10):
        r = np.sort(np.asarray(ref, float).ravel())
        self.r, self.n = r, len(r)
        self.k = max(10, int(tail_fraction * self.n))
        self.u = r[self.n - self.k]
        self.beta = max(np.mean(r[self.n - self.k:] - self.u), 1e-12)

    def p(self, s):
        s = np.asarray(s, float)
        ge = self.n - np.searchsorted(self.r, s, side="left")
        emp = (1.0 + ge) / (self.n + 1.0)
        tail = (self.k / (self.n + 1.0)) * np.exp(-(s - self.u) / self.beta)
        return np.where(s > self.u, tail, emp)


class PatchCal:
    """per-channel patch calibration: global, or conditional on the position stratum"""

    def __init__(self, maps, mode, stratum, tail_fraction):
        maps = np.asarray(maps, float)                   # (n_img, H, W)
        self.mode = mode
        H, W = maps.shape[1:]
        sy, sx = np.arange(H) // stratum, np.arange(W) // stratum
        self.st = sy[:, None] * (sx.max() + 1) + sx[None, :]
        if mode == "conditional":
            ns = self.st.max() + 1
            self.med = np.zeros(ns)
            self.mad = np.zeros(ns)
            for q in range(ns):
                v = maps[:, self.st == q].ravel()
                self.med[q] = np.median(v)
                self.mad[q] = 1.4826 * np.median(np.abs(v - self.med[q])) + 1e-9
            maps = (maps - self.med[self.st]) / self.mad[self.st]
        self.cal = TailCal(maps, tail_fraction)

    def p(self, m):
        m = np.asarray(m, float)
        if self.mode == "conditional":
            m = (m - self.med[self.st]) / self.mad[self.st]
        return self.cal.p(m)


# ------------------------------------------------------------------ channels
def _nn_dist(Q, B, chunk=2048):
    """1 - max cosine similarity of each row of Q (unit vectors) to the rows of B"""
    out = np.empty(len(Q), np.float32)
    for i in range(0, len(Q), chunk):
        out[i:i + chunk] = 1.0 - (Q[i:i + chunk] @ B.T).max(1)
    return out


def global_bank(train, idx, frac, rng):
    X = train[idx].reshape(-1, train.shape[-1])
    sel = rng.choice(len(X), max(1, int(frac * len(X))), replace=False)
    return np.ascontiguousarray(X[sel], np.float32)


def positional_channel(imgs, train, idx, radius):
    """imgs (n, H, W, d) -> (n, H, W): distance to the training patches near the same position"""
    n, H, W, d = imgs.shape
    out = np.empty((n, H, W), np.float32)
    T = train[idx]
    for a in range(H):
        ya = slice(max(0, a - radius), min(H, a + radius + 1))
        for b in range(W):
            xb = slice(max(0, b - radius), min(W, b + radius + 1))
            B = np.ascontiguousarray(T[:, ya, xb].reshape(-1, d), np.float32)
            out[:, a, b] = 1.0 - (imgs[:, a, b] @ B.T).max(1)
    return out


def image_descriptor(imgs):
    m = imgs.mean((1, 2))
    return m / (np.linalg.norm(m, axis=-1, keepdims=True) + 1e-12)


def channels(imgs, train, idx, cfg, rng):
    """all channels for a set of images against the training images `idx`"""
    imgs = np.asarray(imgs, np.float32)
    n, H, W, d = imgs.shape
    B = global_bank(train, idx, cfg["bank_fraction"], rng)
    F = _nn_dist(imgs.reshape(-1, d), B).reshape(n, H, W)
    P = positional_channel(imgs, train, idx, cfg["pos_radius"])
    Cm = np.stack([C.contrast(u) for u in imgs])
    O = np.stack([C.orientation_channel(u, cfg["o_rin"], cfg["o_rout"], "full") for u in imgs])
    G = _nn_dist(image_descriptor(imgs), image_descriptor(train[idx]))
    return dict(F=F, P=P, C=Cm, O=O, G=G)


def baseline_models(train, cfg, rng):
    X = global_bank(train, np.arange(len(train)), 0.02, rng)
    return dict(ecod=C.ECOD().fit(X), iforest=IsolationForest(n_estimators=200, random_state=cfg["seed"]).fit(X))


# ------------------------------------------------------------------ per category
def load(cat):
    meta = json.load(open(os.path.join(CACHE, "%s_meta.json" % cat)))
    tr = np.load(os.path.join(CACHE, "%s_train.npy" % cat)).astype(np.float32)
    va = np.load(os.path.join(CACHE, "%s_validation.npy" % cat)).astype(np.float32)
    return meta, tr, va


def calibrate(meta, tr, va, cfg, rng):
    """channel maps of anomaly-free calibration images (scored against the full training bank, exactly as test images are) and the patch calibrators"""
    vch = channels(va, tr, np.arange(len(tr)), cfg, rng)
    cals = {k: {mode: PatchCal(vch[k], mode, cfg["stratum"], cfg["tail_fraction"]) for mode in ("global", "conditional")} for k in ("F", "P", "C", "O")}
    return vch, cals


def image_scores(ch, cals, cv_img=None):
    """patch p-values -> image statistics for the declared method and the comparators"""
    out = {}
    pc = {k: cals[k]["conditional"].p(ch[k]) for k in ("F", "P", "C", "O")}
    pg = {k: cals[k]["global"].p(ch[k]) for k in ("F", "P", "C", "O")}
    n = ch["F"].shape[0]
    flat = lambda a: a.reshape(n, -1)
    out["patch-min FPC conditional"] = -np.log(np.stack([flat(pc[k]) for k in PATCH_CH]).min(0).min(1))
    out["patch-min FPC global"] = -np.log(np.stack([flat(pg[k]) for k in PATCH_CH]).min(0).min(1))
    out["patch-min FPCO conditional"] = -np.log(np.stack([flat(pc[k]) for k in PATCH_CH + ["O"]]).min(0).min(1))
    out["max-rank (F, C) global [KBS-style]"] = -np.log(np.stack([flat(pg[k]) for k in ("F", "C")]).min(0).min(1))
    out["fisher FPC conditional"] = np.max(sum(-2 * np.log(flat(pc[k])) for k in PATCH_CH), 1)
    out["cauchy FPC conditional"] = np.max(np.mean([np.tan((0.5 - np.clip(flat(pc[k]), 1e-15, 1 - 1e-15)) * np.pi) for k in PATCH_CH], 0), 1)
    for k in ("F", "P", "C", "O"):
        out["%s alone (max patch)" % k] = flat(ch[k]).max(1)
    out["G alone (global kNN)"] = ch["G"]
    maps = dict(dacf=np.stack([pc[k] for k in PATCH_CH]).min(0))
    return out, maps


def _subset(ch, idx):
    return {k: v[idx] for k, v in ch.items()}


def _image_level(cal_img, cal_G, tail):
    """image-level calibrators of the patch statistic and of G, and the dependence-aware null of their minimum (all on calibration images)"""
    c_t = TailCal(cal_img["patch-min FPC conditional"], tail)
    c_g = TailCal(cal_G, tail)
    null_min = np.sort(np.minimum(c_t.p(cal_img["patch-min FPC conditional"]), c_g.p(cal_G)))

    def dacf(img_s, G):
        m = np.minimum(c_t.p(img_s["patch-min FPC conditional"]), c_g.p(G))
        return (1.0 + np.searchsorted(null_min, m, side="right")) / (len(null_min) + 1.0), m
    return dacf


def run_category(cat, cfg, split="test"):
    """split='validation': anomaly-free split-half check (calibrate on one half of the validation images, measure false alarms on the other);
    split='test': calibrate on all validation images and score the test images."""
    t0 = time.time()
    meta, tr, va = load(cat)
    rng = np.random.default_rng(cfg["seed"])
    res = dict(category=cat)
    if split != "test":
        half = rng.permutation(len(va))
        A, B = half[: len(va) // 2], half[len(va) // 2:]
        vch_all = channels(va, tr, np.arange(len(tr)), cfg, rng)
        chA, chB = _subset(vch_all, A), _subset(vch_all, B)
        cals = {k: {mode: PatchCal(chA[k], mode, cfg["stratum"], cfg["tail_fraction"]) for mode in ("global", "conditional")} for k in ("F", "P", "C", "O")}
        iA, _ = image_scores(chA, cals)
        iB, mB = image_scores(chB, cals)
        dacf = _image_level(iA, chA["G"], cfg["tail_fraction"])
        pB, _ = dacf(iB, chB["G"])
        res["halfB_image_far"] = {a: float(np.mean(pB <= a)) for a in (0.05, 0.1, 0.2)}
        res["halfB_patch_far_bonferroni"] = {a: float(np.mean(mB["dacf"] <= a / 3)) for a in (0.01, 0.001)}
        res["n_validation"] = int(len(va))
        res["seconds"] = time.time() - t0
        return res
    vch, cals = calibrate(meta, tr, va, cfg, rng)
    v_img, _ = image_scores(vch, cals)
    dacf = _image_level(v_img, vch["G"], cfg["tail_fraction"])
    res["t_calibration"] = time.time() - t0
    te = np.load(os.path.join(CACHE, "%s_test.npy" % cat)).astype(np.float32)
    masks = np.load(os.path.join(CACHE, "%s_test_masks.npy" % cat))
    types = np.array(meta["test_types"])
    t1 = time.time()
    tch = channels(te, tr, np.arange(len(tr)), cfg, rng)
    t_img, tmaps = image_scores(tch, cals)
    p_dacf, mmin = dacf(t_img, tch["G"])
    t_img["DACF"] = -np.log(mmin)
    t_img["DACF (patch channels only)"] = t_img["patch-min FPC conditional"]
    bm = baseline_models(tr, cfg, rng)
    d = te.shape[-1]
    flat = te.reshape(-1, d)
    t_img["ECOD (patch tokens, max)"] = bm["ecod"].score(flat).reshape(len(te), -1).max(1)
    t_img["isolation forest (patch tokens, max)"] = (-bm["iforest"].score_samples(flat)).reshape(len(te), -1).max(1)
    res["t_test_per_image"] = (time.time() - t1) / len(te)
    good = types == "good"
    res["image_auroc"] = {}
    for nm, s in t_img.items():
        r = {}
        for ty in ("logical_anomalies", "structural_anomalies"):
            sel = good | (types == ty)
            r[ty] = float(roc_auc_score(types[sel] == ty, s[sel]))
        r["worst"] = min(r.values())
        r["all"] = float(roc_auc_score(~good, s))
        res["image_auroc"][nm] = r
    res["patch_auroc"] = {}
    pmaps = {"DACF (patch min-p, conditional)": -np.log(tmaps["dacf"]), "F alone": tch["F"], "P alone": tch["P"], "C alone": tch["C"]}
    for nm, mp in pmaps.items():
        r = {}
        for ty in ("logical_anomalies", "structural_anomalies"):
            pos = mp[(types == ty)][masks[types == ty] > 0]
            neg = mp[good].ravel()
            r[ty] = float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])) if len(pos) else np.nan
        res["patch_auroc"][nm] = r
    res["test_good_image_far"] = {a: float(np.mean(p_dacf[good] <= a)) for a in (0.05, 0.1, 0.2)}
    res["scores"] = {nm: [float(x) for x in s] for nm, s in t_img.items()}
    res["types"] = types.tolist()
    return res


def boot_worst(types, a, b, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    types = np.asarray(types)
    groups = {t: np.where(types == t)[0] for t in ("good", "logical_anomalies", "structural_anomalies")}

    def worst(s, idx):
        g = idx["good"]
        v = []
        for ty in ("logical_anomalies", "structural_anomalies"):
            i = idx[ty]
            v.append(roc_auc_score(np.r_[np.zeros(len(g)), np.ones(len(i))], np.r_[s[g], s[i]]))
        return min(v)
    a, b = np.asarray(a), np.asarray(b)
    est = worst(a, groups) - worst(b, groups)
    ds = []
    for _ in range(B):
        idx = {t: rng.choice(v, len(v)) for t, v in groups.items()}
        ds.append(worst(a, idx) - worst(b, idx))
    return est, ds


# ------------------------------------------------------------------ protocol
STUDY_FILES = ["dmkd_loco.py", "dmkd_core.py", "dmkd_loco_extract.py"]
COMPARATORS = ["F alone (max patch)", "max-rank (F, C) global [KBS-style]", "patch-min FPC global", "P alone (max patch)", "G alone (global kNN)",
               "fisher FPC conditional", "cauchy FPC conditional", "ECOD (patch tokens, max)", "isolation forest (patch tokens, max)"]
SUCCESS = {"L1": "mean over the five categories of the worst-type image AUROC of DACF exceeds that of F alone (PatchCore-like), category-stratified paired bootstrap 95% interval above zero",
           "L2": "DACF worst-type image AUROC exceeds that of max-rank (F, C) global [the earlier study's rule], interval above zero",
           "L3": "position-conditional calibration does not reduce the mean worst-type AUROC relative to global calibration (patch-min FPC) by more than 0.01"}


def code_hash():
    h = hashlib.sha256()
    for f in STUDY_FILES:
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()


def check():
    """anomaly-free checks only (training and validation images): runtime and false-alarm calibration"""
    out = {}
    for cat in CATS:
        r = run_category(cat, CFG, split="validation")
        out[cat] = r
        print(cat, r)
    with open(os.path.join(RES, "dmkd_loco_check.json"), "w") as fh:
        json.dump(out, fh, indent=1)


def freeze():
    fr = dict(created_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), config=CFG, categories=CATS, patch_channels=PATCH_CH, image_channel="G",
              primary_endpoint="mean over categories of the worst-type (logical, structural) image AUROC of DACF", comparators=COMPARATORS, success_criteria=SUCCESS,
              code_sha256=code_hash(), backbone="timm vit_small_patch14_dinov2.lvd142m, final-layer patch tokens, L2-normalised, ~1024 patches per image")
    with open(os.path.join(RES, "dmkd_loco_frozen.json"), "w") as fh:
        json.dump(fr, fh, indent=1)
    print("frozen", fr["created_utc"])


def test():
    fr = json.load(open(os.path.join(RES, "dmkd_loco_frozen.json")))
    if code_hash() != fr["code_sha256"]:
        raise SystemExit("code differs from the frozen hash; refusing to run")
    per = {}
    for cat in CATS:
        per[cat] = run_category(cat, fr["config"], "test")
        print(cat, {k: round(v["worst"], 3) for k, v in per[cat]["image_auroc"].items()}, flush=True)
    methods = list(per[CATS[0]]["image_auroc"].keys())
    mean = {m: {k: float(np.mean([per[c]["image_auroc"][m][k] for c in CATS])) for k in ("logical_anomalies", "structural_anomalies", "worst", "all")} for m in methods}
    comps = {}
    for cmp in COMPARATORS:
        est, ds = [], []
        for i, c in enumerate(CATS):
            e, d = boot_worst(per[c]["types"], per[c]["scores"]["DACF"], per[c]["scores"][cmp], seed=i)
            est.append(e)
            ds.append(d)
        ds = np.mean(np.array(ds), 0)
        comps[cmp] = [float(np.mean(est)), [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]]
    L1 = comps["F alone (max patch)"][1][0] > 0
    L2 = comps["max-rank (F, C) global [KBS-style]"][1][0] > 0
    L3 = mean["patch-min FPC conditional"]["worst"] - mean["patch-min FPC global"]["worst"] >= -0.01
    out = dict(frozen=fr["created_utc"], mean=mean, dacf_minus=comps, success=dict(L1=bool(L1), L2=bool(L2), L3=bool(L3)), per_category=per)
    with open(os.path.join(RES, "dmkd_loco_test.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for m, v in sorted(mean.items(), key=lambda x: -x[1]["worst"]):
        print("%-42s logical %.3f structural %.3f worst %.3f all %.3f" % (m, v["logical_anomalies"], v["structural_anomalies"], v["worst"], v["all"]))
    print(json.dumps(comps, indent=1))
    print(out["success"])


if __name__ == "__main__":
    {"check": check, "freeze": freeze, "test": test}[sys.argv[1]]()
