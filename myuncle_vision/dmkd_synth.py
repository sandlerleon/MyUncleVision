# -*- coding: utf-8 -*-
"""DMKD study, synthetic part: development, freeze, frozen test, and the secondary experiments (E2 complementarity, E3 calibration, E4 orientation law, E6 shift,
E7 ablation/contamination, E8 scaling).

One-class setting: for every condition, anomaly-free reference lattices of the same generator are available (bank for the feature channel, calibration set for the channel
p-values, and a separate set for the null law of the minimum p-value).

    python -m myuncle_vision.dmkd_synth dev | freeze | test | e2 | e6 | e7 | e8
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors

from . import dmkd_core as C
from . import dmkd_gen as DG
from . import dmkd_theory as TH

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
TYPES = {1: "feature", 2: "shuffle", 3: "rotation", 4: "reflection", 5: "translation"}
N_REF = 10                       # lattices per reference role (bank, calibration, null of the minimum)

# --------------------------------------------------------------------------------------------- configuration (fixed on development, then frozen)
CONFIG = dict(k=5, bank_sites=10000, n_strata=5, ctx_window=15, o_rin=3, o_rout=7, o_variant="full", f_channels=None)


def _gen(spec, seed):
    g = spec["gen"]
    kw = dict(spec.get("kw", {}))
    if g == "G5":
        return DG.gen5(seed, **kw)[:2]
    return DG.mixed(g, seed, **kw)


def _clean(spec, seed):
    g = spec["gen"]
    kw = dict(spec.get("kw", {}))
    ckw = {k: v for k, v in kw.items() if k in ("n", "d", "kappa", "noise", "psi_range")}
    if spec.get("ref_kw"):
        ckw.update(spec["ref_kw"])
    if spec.get("contaminated"):
        return _gen(dict(gen=g, kw={**kw, **spec.get("ref_kw", {})}), seed)[0]
    return DG.clean(g, seed, **ckw)


def channel_maps(U, bank_nn, cfg, seed=0):
    out = dict(F_bank=C.knn_rarity(U, bank_nn, cfg["k"]), F_within=C.within_iforest(U, seed), C=C.contrast(U),
               O=C.orientation_channel(U, cfg["o_rin"], cfg["o_rout"], cfg["o_variant"]))
    return out


def baseline_maps(U, models):
    flat_ctx = C.ctx_features(U).reshape(-1, 2 * U.shape[-1])
    flat_jet = C.jet_features(U).reshape(-1, 3 * U.shape[-1])
    sh = U.shape[:2]
    return {"contextual LOF": C.site_model_score(models["lof_ctx"], flat_ctx).reshape(sh),
            "ECOD (context)": C.site_model_score(models["ecod_ctx"], flat_ctx).reshape(sh),
            "ECOD (jet)": C.site_model_score(models["ecod_jet"], flat_jet).reshape(sh),
            "isolation forest (jet)": C.site_model_score(models["if_jet"], flat_jet).reshape(sh)}


def build_reference(spec, seed0, cfg):
    """bank (F), calibration lattices and null lattices for one condition"""
    bank_L = [_clean(spec, seed0 + i) for i in range(N_REF)]
    cal_L = [_clean(spec, seed0 + 100 + i) for i in range(N_REF)]
    nul_L = [_clean(spec, seed0 + 200 + i) for i in range(N_REF)]
    d = bank_L[0].shape[-1]
    bank = np.concatenate([U.reshape(-1, d) for U in bank_L])
    rng = np.random.default_rng(seed0)
    bank = bank[rng.choice(len(bank), min(cfg["bank_sites"], len(bank)), replace=False)]
    nn = NearestNeighbors(n_neighbors=cfg["k"]).fit(bank)
    ctx_feat = np.concatenate([C.ctx_features(U).reshape(-1, 2 * d) for U in bank_L])
    jet_feat = np.concatenate([C.jet_features(U).reshape(-1, 3 * d) for U in bank_L])
    sub = rng.choice(len(ctx_feat), min(5000, len(ctx_feat)), replace=False)
    models = dict(lof_ctx=C.fit_site_model("lof", ctx_feat[sub]), ecod_ctx=C.fit_site_model("ecod", ctx_feat),
                  ecod_jet=C.fit_site_model("ecod", jet_feat), if_jet=C.fit_site_model("iforest", jet_feat[sub], seed0))
    calm = [channel_maps(U, nn, cfg, seed0 + 100 + i) for i, U in enumerate(cal_L)]
    calz = [C.context_level(U, cfg["ctx_window"]) for U in cal_L]
    nulm = [channel_maps(U, nn, cfg, seed0 + 200 + i) for i, U in enumerate(nul_L)]
    nulz = [C.context_level(U, cfg["ctx_window"]) for U in nul_L]
    cal = {}
    for ch in calm[0]:
        rs = np.concatenate([m[ch].ravel() for m in calm])
        rz = np.concatenate([z.ravel() for z in calz])
        cal[ch] = {"global": C.Calibrator(rs, mode="global"), "conditional": C.Calibrator(rs, rz, cfg["n_strata"], "conditional")}
    base_cal = {}
    calb = [baseline_maps(U, models) for U in cal_L]
    for nm in calb[0]:
        base_cal[nm] = C.Calibrator(np.concatenate([b[nm].ravel() for b in calb]), mode="global")
    return dict(nn=nn, models=models, cal=cal, base_cal=base_cal, nul=(nulm, nulz))


def null_min(ref, channels, mode):
    nulm, nulz = ref["nul"]
    out = []
    for m, z in zip(nulm, nulz):
        P = np.stack([ref["cal"][ch][mode].pvalue(m[ch], z) for ch in channels])
        out.append(P.min(0).ravel())
    return np.concatenate(out)


def method_scores(U, ref, cfg, seed, f_channels):
    """all fused methods and baselines for one test lattice; returns {name: map} and {name: p-value map} for calibrated ones"""
    m = channel_maps(U, ref["nn"], cfg, seed)
    z = C.context_level(U, cfg["ctx_window"])
    P = {mode: {ch: ref["cal"][ch][mode].pvalue(m[ch], z) for ch in m} for mode in ("global", "conditional")}
    out, pv = {}, {}
    for ch in m:
        out["channel " + ch] = -np.log(P["global"][ch])
    chans3 = list(f_channels) + ["C", "O"]
    chans2 = list(f_channels) + ["C"]
    for mode in ("global", "conditional"):
        for rule in ("minp", "fisher", "cauchy"):
            for nm, ch in (("FCO", chans3), ("FC", chans2)):
                out["%s %s %s" % (rule, nm, mode)] = C.fuse(np.stack([P[mode][c] for c in ch]), rule)
    nm_c = ref["null_min"]["conditional"]
    out["DACF"] = C.fuse(np.stack([P["conditional"][c] for c in chans3]), "dacf", nm_c)
    pv["DACF"] = C.dacf_pvalue(np.stack([P["conditional"][c] for c in chans3]), nm_c)
    pv["DACF global"] = C.dacf_pvalue(np.stack([P["global"][c] for c in chans3]), ref["null_min"]["global"])
    Pc = np.stack([P["conditional"][c] for c in chans3])
    pv["Bonferroni (conditional)"] = np.minimum(1, len(chans3) * Pc.min(0))
    pv["independence (conditional)"] = 1 - (1 - Pc.min(0)) ** len(chans3)
    # earlier-study rule: max of the reference ranks of the within-lattice isolation forest and the Shekhar statistic
    out["max(IF, Shekhar) [KBS stage-2]"] = C.fuse(np.stack([P["global"]["F_within"], P["global"]["C"]]), "minp")
    out["F_bank alone (PatchCore-like)"] = out["channel F_bank"]
    b = baseline_maps(U, ref["models"])
    for nm, v in b.items():
        out[nm] = v
    return out, pv


def type_ap(kind, score):
    k, s = kind.ravel(), np.asarray(score, float).ravel()
    res = {}
    for t, nm in TYPES.items():
        if (k == t).any():
            msk = (k == t) | (k == 0)
            res[nm] = float(average_precision_score((k[msk] == t).astype(int), s[msk]))
            res[nm + "_auroc"] = float(roc_auc_score((k[msk] == t).astype(int), s[msk]))
    return res


def run_condition(args):
    name, spec, n_lat, seed0, cfg, f_channels = args
    t0 = time.perf_counter()
    ref = build_reference(spec, seed0 + 900000, cfg)
    chans3 = list(f_channels) + ["C", "O"]
    ref["null_min"] = {mode: null_min(ref, chans3, mode) for mode in ("global", "conditional")}
    t_ref = time.perf_counter() - t0
    per = {}
    times = []
    for i in range(n_lat):
        U, kind = _gen(spec, seed0 + i)
        t1 = time.perf_counter()
        sc, _ = method_scores(U, ref, cfg, seed0 + i, f_channels)
        times.append(time.perf_counter() - t1)
        for nm, s in sc.items():
            per.setdefault(nm, []).append(type_ap(kind, s))
    # false-positive calibration on held-out anomaly-free lattices of the same generator
    fpr = {}
    for i in range(10):
        U = _clean(spec, seed0 + 500000 + i)
        _, pv = method_scores(U, ref, cfg, seed0 + 500000 + i, f_channels)
        for nm, p in pv.items():
            for a in (0.01, 0.001):
                fpr.setdefault("%s @%g" % (nm, a), []).append(float((p <= a).mean()))
    return name, dict(per=per, fpr={k: float(np.mean(v)) for k, v in fpr.items()}, t_ref=t_ref, t_lattice=float(np.mean(times)))


def summarize(per, types=None):
    out = {}
    for nm, lst in per.items():
        ty = [t for t in TYPES.values() if all(t in d for d in lst)] if types is None else types
        means = {t: float(np.mean([d[t] for d in lst])) for t in ty}
        aurocs = {t: float(np.mean([d[t + "_auroc"] for d in lst])) for t in ty}
        out[nm] = dict(ap=means, auroc=aurocs, worst=float(min(means.values())) if means else np.nan)
    return out


def pooled_worst(results, names, method, types):
    vals = {t: [] for t in types}
    for nm in names:
        for d in results[nm]["per"][method]:
            for t in types:
                if t in d:
                    vals[t].append(d[t])
    return min(np.mean(v) for v in vals.values() if v)


def paired_boot(results, names, a, b, types, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = {nm: len(results[nm]["per"][a]) for nm in names}
    diffs = []
    for _ in range(B):
        res = {}
        for nm in names:
            sel = rng.integers(0, idx[nm], idx[nm])
            res[nm] = {"per": {m: [results[nm]["per"][m][j] for j in sel] for m in (a, b)}}
        diffs.append(pooled_worst(res, names, a, types) - pooled_worst(res, names, b, types))
    est = pooled_worst(results, names, a, types) - pooled_worst(results, names, b, types)
    return float(est), [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def _run_all(conds, cfg, f_channels, workers=8):
    jobs = [(nm, sp, sp.get("n_lat", 30), sp["seed0"], cfg, f_channels) for nm, sp in conds.items()]
    out = {}
    with ProcessPoolExecutor(min(workers, len(jobs))) as ex:
        for nm, r in ex.map(run_condition, jobs):
            out[nm] = r
            print(nm, "done", "%.1f s/lattice" % r["t_lattice"], flush=True)
    return out


def _save(obj, name):
    os.makedirs(RES, exist_ok=True)
    p = os.path.join(RES, name)
    with open(p, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    return p


# --------------------------------------------------------------------------------------------- development
DEV = {
    "dev G1 (feature+shuffle)": dict(gen="G1", kw=dict(s=2.0, delta=1.0, rot=0), seed0=60000, n_lat=20),
    "dev G2 (feature+shuffle)": dict(gen="G2", kw=dict(rot=0), seed0=61000, n_lat=20),
    "dev G5 kappa=2 (feature+shuffle+rotation)": dict(gen="G5", kw=dict(kappa=2.0, rot=2), seed0=62000, n_lat=20),
}
F_OPTIONS = {"bank": ["F_bank"], "within": ["F_within"], "both": ["F_bank", "F_within"]}


def dev():
    out = {}
    for opt, fch in F_OPTIONS.items():
        r = _run_all(DEV, CONFIG, fch)
        out[opt] = {nm: summarize(v["per"]) for nm, v in r.items()}
        out[opt + " fpr"] = {nm: v["fpr"] for nm, v in r.items()}
        out[opt + " mean worst DACF"] = float(np.mean([out[opt][nm]["DACF"]["worst"] for nm in DEV]))
        print(opt, "DACF mean worst-type AP over dev conditions: %.3f" % out[opt + " mean worst DACF"])
    best = max(F_OPTIONS, key=lambda o: out[o + " mean worst DACF"])
    out["selected_f_channels"] = best
    _save(out, "dmkd_dev.json")
    print("selected feature channel(s):", best)


# --------------------------------------------------------------------------------------------- frozen test
TEST = {
    "G3 mixed (feature+shuffle+rotation)": dict(gen="G3", kw=dict(rot=2), seed0=70000),
    "G4 mixed (feature+shuffle+rotation)": dict(gen="G4", kw=dict(rot=2), seed0=71000),
    "G5 kappa=4 mixed (feature+shuffle+rotation)": dict(gen="G5", kw=dict(kappa=4.0, rot=2), seed0=72000),
    "G1 (feature+shuffle)": dict(gen="G1", kw=dict(s=2.0, delta=1.0, rot=0), seed0=73000),
    "G2 (feature+shuffle)": dict(gen="G2", kw=dict(rot=0), seed0=74000),
}
PRIMARY = ["G3 mixed (feature+shuffle+rotation)", "G4 mixed (feature+shuffle+rotation)", "G5 kappa=4 mixed (feature+shuffle+rotation)"]
PRIMARY_TYPES = ["feature", "shuffle", "rotation"]
COMPARATORS = ["max(IF, Shekhar) [KBS stage-2]", "minp FCO global", "fisher FCO conditional", "cauchy FCO conditional", "minp FC conditional",
               "contextual LOF", "ECOD (jet)", "isolation forest (jet)", "F_bank alone (PatchCore-like)"]
SUCCESS = {
    "S1": "DACF pooled worst-type AP over the three primary conditions exceeds max(IF, Shekhar) [KBS stage-2], paired 95% interval above zero",
    "S2": "rotation AUROC of channel O within 0.10 of its plug-in prediction from anomaly-free lattices on each primary generator",
    "S3": "DACF false-positive rate at alpha = 0.01 between 0.005 and 0.02 on held-out anomaly-free lattices of every test generator",
    "S4": "conditional calibration does not reduce the pooled worst-type AP relative to global calibration of the same min-p fusion by more than 0.02",
}
STUDY_FILES = ["dmkd_core.py", "dmkd_gen.py", "dmkd_synth.py", "dmkd_theory.py", "kbs_study.py", "kbs_stage2.py", "kbs_stage3.py", "gating.py"]


def code_hash():
    h = hashlib.sha256()
    for f in STUDY_FILES:
        with open(os.path.join(HERE, f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def orientation_predictions(cfg, n=10):
    """plug-in AUROC of the orientation channel from anomaly-free lattices only (Proposition, Section 4)"""
    out = {}
    for nm, sp in {**{k: TEST[k] for k in PRIMARY}, **{"G5 kappa=%g" % k: dict(gen="G5", kw=dict(kappa=k)) for k in (0, 1, 2, 8, 16)}}.items():
        xs = []
        for i in range(n):
            U = _clean(sp, 880000 + i)
            _, X = C.orientation_channel(U, cfg["o_rin"], cfg["o_rout"], cfg["o_variant"], return_x=True)
            xs.append(X.ravel())
        out[nm] = TH.orientation_auroc_from_null(np.concatenate(xs))
    return out


def freeze():
    devr = json.load(open(os.path.join(RES, "dmkd_dev.json")))
    cfg = dict(CONFIG, f_channels=F_OPTIONS[devr["selected_f_channels"]])
    fr = dict(created_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), config=cfg, test_conditions=TEST, primary_conditions=PRIMARY,
              primary_types=PRIMARY_TYPES, primary_endpoint="pooled worst-type AP (min over feature, shuffle, rotation of the per-type AP averaged over all lattices of the primary conditions)",
              comparators=COMPARATORS, success_criteria=SUCCESS, orientation_predictions=orientation_predictions(cfg), code_sha256=code_hash(), lattices_per_condition=30)
    p = _save(fr, "dmkd_frozen.json")
    print(json.dumps(fr["orientation_predictions"], indent=1))
    print("frozen ->", p)


def test():
    fr = json.load(open(os.path.join(RES, "dmkd_frozen.json")))
    if code_hash() != fr["code_sha256"]:
        raise SystemExit("code differs from the frozen hash; refusing to run the frozen test")
    cfg = fr["config"]
    r = _run_all(fr["test_conditions"], cfg, cfg["f_channels"])
    summ = {nm: summarize(v["per"]) for nm, v in r.items()}
    primary = {}
    methods = list(r[PRIMARY[0]]["per"].keys())
    for m in methods:
        primary[m] = pooled_worst(r, PRIMARY, m, PRIMARY_TYPES)
    comps = {c: paired_boot(r, PRIMARY, "DACF", c, PRIMARY_TYPES) for c in COMPARATORS}
    sec = {}
    for nm in ("G1 (feature+shuffle)", "G2 (feature+shuffle)"):
        sec[nm] = {c: paired_boot(r, [nm], "DACF", c, ["feature", "shuffle"]) for c in COMPARATORS}
    rot = {nm: summ[nm]["channel O"]["auroc"].get("rotation") for nm in PRIMARY}
    s1 = comps["max(IF, Shekhar) [KBS stage-2]"][1][0] > 0
    s2 = {nm: abs(rot[nm] - fr["orientation_predictions"][nm]) <= 0.10 for nm in PRIMARY}
    s3 = {nm: 0.005 <= r[nm]["fpr"]["DACF @0.01"] <= 0.02 for nm in r}
    s4 = primary["minp FCO conditional"] - primary["minp FCO global"] >= -0.02
    out = dict(frozen=fr["created_utc"], summary=summ, primary_pooled_worst=primary, dacf_minus=comps, secondary=sec, rotation_auroc_O=rot,
               fpr={nm: v["fpr"] for nm, v in r.items()}, timing={nm: dict(t_lattice=v["t_lattice"], t_ref=v["t_ref"]) for nm, v in r.items()},
               success=dict(S1=bool(s1), S2=s2, S3=s3, S4=bool(s4)), per_lattice={nm: v["per"] for nm, v in r.items()})
    _save(out, "dmkd_test.json")
    print("pooled worst-type AP:", json.dumps({k: round(v, 3) for k, v in sorted(primary.items(), key=lambda x: -x[1])[:14]}, indent=1))
    print("DACF minus:", json.dumps(comps, indent=1))
    print("success:", out["success"])


# --------------------------------------------------------------------------------------------- secondary experiments
def e4():
    """orientation detectability law on G5: kappa sweep, patch size, and reflection / translation"""
    fr = json.load(open(os.path.join(RES, "dmkd_frozen.json")))
    cfg = fr["config"]
    conds = {}
    for kp in (0, 1, 2, 4, 8, 16):
        conds["G5 kappa=%g rotation" % kp] = dict(gen="G5", kw=dict(kappa=kp, rot=2, flip=0, translate=0), seed0=81000 + 100 * kp, n_lat=20)
    for b in (4, 8, 10):
        conds["G5 kappa=4 rotation b=%d" % b] = dict(gen="G5", kw=dict(kappa=4.0, rot=2, b=b), seed0=82000 + 10 * b, n_lat=20)
    conds["G5 kappa=4 reflection+translation"] = dict(gen="G5", kw=dict(kappa=4.0, rot=0, flip=2, translate=2), seed0=83000, n_lat=20)
    conds["G5 kappa=16 reflection+translation"] = dict(gen="G5", kw=dict(kappa=16.0, rot=0, flip=2, translate=2), seed0=83500, n_lat=20)
    r = _run_all(conds, cfg, cfg["f_channels"])
    summ = {nm: summarize(v["per"]) for nm, v in r.items()}
    preds = {}
    for kp in (0, 1, 2, 4, 8, 16):
        xs = []
        for i in range(10):
            U = DG.clean("G5", 890000 + i, kappa=kp)
            _, X = C.orientation_channel(U, cfg["o_rin"], cfg["o_rout"], cfg["o_variant"], return_x=True)
            xs.append(X.ravel())
        x = np.concatenate(xs)
        preds["G5 kappa=%g rotation" % kp] = dict(pred=TH.orientation_auroc_from_null(x), rho_theta=float(np.mean(x)))
    # domain walls: share of wall sites among the top 3% of O on anomaly-free two-domain lattices
    from scipy import ndimage as ndi
    walls = {}
    for kp in (4, 16):
        sh = []
        for i in range(20):
            U, _k, side = DG.gen5(84000 + i, kappa=kp, rot=0, shuffle=False, prev_f=0, domains=True)
            wall = ndi.binary_dilation(side, iterations=2) & ~ndi.binary_erosion(side, iterations=2)
            O = C.orientation_channel(U, cfg["o_rin"], cfg["o_rout"], cfg["o_variant"])
            top = O >= np.quantile(O, 0.97)
            sh.append([float(wall.mean()), float(wall[top].mean())])
        walls["kappa=%g" % kp] = dict(wall_share_sites=float(np.mean([s[0] for s in sh])), wall_share_top3=float(np.mean([s[1] for s in sh])))
    _save(dict(summary=summ, predictions=preds, walls=walls), "dmkd_e4.json")
    for nm in conds:
        s = summ[nm]["channel O"]
        print(nm, {k: round(v, 3) for k, v in s["auroc"].items()}, preds.get(nm))
    print(walls)


def e2():
    """complementarity budget: score-level Gamma vs observed fusion gain on the G1 detectability grid (feature strength x disruption)"""
    fr = json.load(open(os.path.join(RES, "dmkd_frozen.json")))
    cfg = fr["config"]
    conds = {}
    for s in (1.0, 2.0, 3.0):
        for dl in (0.2, 0.6, 1.0):
            conds["G1 s=%g delta=%g" % (s, dl)] = dict(gen="G1", kw=dict(s=s, delta=dl, rot=0), seed0=85000 + int(100 * s) + int(1000 * dl), n_lat=10)
    jobs = [(nm, sp, cfg) for nm, sp in conds.items()]
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(_e2_job, jobs))
    g = np.array([r["gamma"] for r in rows])
    gain = np.array([r["gain_ap_all"] for r in rows])
    from scipy.stats import spearmanr
    out = dict(rows=rows, spearman=float(spearmanr(g, gain)[0]), pearson=float(np.corrcoef(g, gain)[0, 1]))
    _save(out, "dmkd_e2.json")
    print(json.dumps(out, indent=1))


def _e2_job(args):
    nm, spec, cfg = args
    ref = build_reference(spec, spec["seed0"] + 900000, cfg)
    f0, c0, f1, c1, apF, apC, apFC = [], [], [], [], [], [], []
    for i in range(spec["n_lat"]):
        U, kind = _gen(spec, spec["seed0"] + i)
        m = channel_maps(U, ref["nn"], cfg, spec["seed0"] + i)
        pf = ref["cal"]["F_bank"]["global"].pvalue(m["F_bank"])
        pc = ref["cal"]["C"]["global"].pvalue(m["C"])
        k = kind.ravel()
        rf, rc = 1 - pf.ravel(), 1 - pc.ravel()
        f0.append(rf[k == 0]); c0.append(rc[k == 0]); f1.append(rf[k > 0]); c1.append(rc[k > 0])
        y = (k > 0).astype(int)
        apF.append(average_precision_score(y, -np.log(pf.ravel())))
        apC.append(average_precision_score(y, -np.log(pc.ravel())))
        apFC.append(average_precision_score(y, -np.log(np.minimum(pf, pc).ravel())))
    cm = TH.complementarity(np.concatenate(f0), np.concatenate(c0), np.concatenate(f1), np.concatenate(c1))
    return dict(name=nm, **cm, ap_F=float(np.mean(apF)), ap_C=float(np.mean(apC)), ap_FC=float(np.mean(apFC)),
                gain_ap_all=float(np.mean(apFC) - max(np.mean(apF), np.mean(apC))))


def e6():
    """distribution shift between reference and test lattices; contaminated reference"""
    fr = json.load(open(os.path.join(RES, "dmkd_frozen.json")))
    cfg = fr["config"]
    conds = {
        "G4 ref noise 0.08 -> test noise 0.16": dict(gen="G4", kw=dict(rot=2, noise=0.16), ref_kw=dict(noise=0.08), seed0=86000, n_lat=20),
        "G4 ref noise 0.08 -> test noise 0.08 (no shift)": dict(gen="G4", kw=dict(rot=2, noise=0.08), seed0=86100, n_lat=20),
        "G5 ref kappa=4 -> test kappa=16": dict(gen="G5", kw=dict(kappa=16.0, rot=2), ref_kw=dict(kappa=4.0), seed0=86200, n_lat=20),
        "G5 ref kappa=16 -> test kappa=4": dict(gen="G5", kw=dict(kappa=4.0, rot=2), ref_kw=dict(kappa=16.0), seed0=86300, n_lat=20),
        "G4 contaminated reference": dict(gen="G4", kw=dict(rot=2), contaminated=True, seed0=86400, n_lat=20),
        "G5 kappa=4 contaminated reference": dict(gen="G5", kw=dict(kappa=4.0, rot=2), contaminated=True, seed0=86500, n_lat=20),
    }
    r = _run_all(conds, cfg, cfg["f_channels"])
    out = {nm: dict(summary=summarize(v["per"]), fpr=v["fpr"]) for nm, v in r.items()}
    _save(out, "dmkd_e6.json")
    for nm, v in out.items():
        print(nm, "DACF worst %.3f  global minp %.3f  KBS %.3f  fpr DACF@0.01 %.4f  DACF-global@0.01 %.4f" % (
            v["summary"]["DACF"]["worst"], v["summary"]["minp FCO global"]["worst"], v["summary"]["max(IF, Shekhar) [KBS stage-2]"]["worst"],
            v["fpr"]["DACF @0.01"], v["fpr"]["DACF global @0.01"]))


def e8():
    """runtime and memory per lattice at 32, 64, 128 sites per side (G5 kappa=4)"""
    import tracemalloc
    fr = json.load(open(os.path.join(RES, "dmkd_frozen.json")))
    cfg = fr["config"]
    out = {}
    for n in (32, 64, 128):
        spec = dict(gen="G5", kw=dict(kappa=4.0, rot=2 * (n // 32) ** 2, n=n), seed0=87000 + n)
        ref = build_reference(spec, spec["seed0"] + 900000, cfg)
        ref["null_min"] = {mode: null_min(ref, list(cfg["f_channels"]) + ["C", "O"], mode) for mode in ("global", "conditional")}
        ts, aps = [], []
        for i in range(5):
            U, kind = _gen(spec, spec["seed0"] + i)
            tracemalloc.start()
            t = time.perf_counter()
            m = channel_maps(U, ref["nn"], cfg, i)
            z = C.context_level(U, cfg["ctx_window"])
            P = np.stack([ref["cal"][ch]["conditional"].pvalue(m[ch], z) for ch in list(cfg["f_channels"]) + ["C", "O"]])
            s = C.fuse(P, "dacf", ref["null_min"]["conditional"])
            ts.append(time.perf_counter() - t)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            aps.append(type_ap(kind, s))
        out[n] = dict(seconds=float(np.mean(ts)), peak_MB=peak / 2 ** 20, worst=min(np.mean([a[t] for a in aps]) for t in PRIMARY_TYPES))
        print(n, out[n])
    _save(out, "dmkd_e8.json")


if __name__ == "__main__":
    {"dev": dev, "freeze": freeze, "test": test, "e2": e2, "e4": e4, "e6": e6, "e8": e8}[sys.argv[1]]()
