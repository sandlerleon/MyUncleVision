# -*- coding: utf-8 -*-
"""Figures for the DMKD manuscript (reads results/dmkd_*.json).  python docs/dmkd/make_figs_dmkd.py"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results")
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "figure.dpi": 150})
COL = ["#1f5fa8", "#d1495b", "#2a9d8f", "#e9a03b", "#6c4ab6", "#7a7a7a"]


def load(n):
    return json.load(open(os.path.join(RES, n)))


def save(fig, name):
    fig.savefig(os.path.join(HERE, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(HERE, name + ".eps"), bbox_inches="tight")
    plt.close(fig)


def fig_law():
    e1 = load("dmkd_e1.json")
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    lat = e1["lattice"]
    for c, d in zip(COL, (4, 16, 64)):
        rows = sorted([r for r in lat if r["d"] == d and r["nugget"] == 0.04 and r["L"] == 6 and r["nb"] == 8], key=lambda r: r["ell"])
        rows = list({r["ell"]: r for r in rows}.values())
        x = [r["ell"] for r in rows]
        ax[0].plot(x, [r["predicted"] for r in rows], "-", color=c, label="d = %d" % d)
        ax[0].plot(x, [r["measured"] for r in rows], "o", color=c, ms=3)
    ax[0].set_xlabel("correlation length $\\ell$ (sites)")
    ax[0].set_ylabel("AUROC, rearranged sites")
    ax[0].set_title("(a) lattice; lines: Theorem 1, dots: measured")
    ax[0].legend(frameon=False)
    for c, g in zip(COL, ("rgg", "knn")):
        rows = sorted([r for r in e1["graphs"] if r["graph"] == g], key=lambda r: r["ell"])
        ax[1].plot([r["ell"] for r in rows], [r["predicted"] for r in rows], "-", color=c, label={"rgg": "random geometric graph", "knn": "8-NN graph"}[g])
        ax[1].plot([r["ell"] for r in rows], [r["measured"] for r in rows], "o", color=c, ms=3)
    ax[1].set_xlabel("correlation length $\\ell$")
    ax[1].set_title("(b) irregular graphs, d = 16")
    ax[1].legend(frameon=False)
    allr = lat + e1["graphs"]
    ax[2].plot([0.45, 1.0], [0.45, 1.0], "k:", lw=0.8)
    ax[2].plot([r["predicted"] for r in allr], [r["measured"] for r in allr], "o", ms=2.5, color=COL[0])
    ax[2].set_xlabel("predicted AUROC (Theorem 1)")
    ax[2].set_ylabel("measured AUROC")
    ax[2].set_title("(c) all %d conditions" % len(allr))
    fig.tight_layout()
    save(fig, "fig_law")


def fig_orient():
    from myuncle_vision import dmkd_core as C, dmkd_gen as DG
    e4 = load("dmkd_e4.json")
    fr = load("dmkd_frozen.json")
    te = load("dmkd_test.json")
    fig = plt.figure(figsize=(7.2, 2.5))
    ax = fig.add_subplot(1, 4, 1)
    ks = [0, 1, 2, 4, 8, 16]
    meas = [e4["summary"]["G5 kappa=%g rotation" % k]["channel O"]["auroc"]["rotation"] for k in ks]
    pred = [e4["predictions"]["G5 kappa=%g rotation" % k]["pred"] for k in ks]
    xs = np.arange(len(ks))
    ax.plot(xs, pred, "-", color=COL[1], label="predicted (normal data only)")
    ax.plot(xs, meas, "o", color=COL[0], ms=4, label="measured")
    for nm, mk in (("G3 mixed (feature+shuffle+rotation)", "s"), ("G4 mixed (feature+shuffle+rotation)", "^")):
        pass
    ax.set_xticks(xs)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("orientation order $\\kappa$ (G5)")
    ax.set_ylabel("AUROC of O, rotated patches")
    ax.set_ylim(0.45, 1.02)
    ax.legend(frameon=False, loc="upper left", fontsize=6)
    ax.set_title("(a) orientation law")
    ax2 = fig.add_subplot(1, 4, 2)
    pr = fr["orientation_predictions"]
    names = [("G3", "G3 mixed (feature+shuffle+rotation)"), ("G4", "G4 mixed (feature+shuffle+rotation)"), ("G5 $\\kappa$=4", "G5 kappa=4 mixed (feature+shuffle+rotation)")]
    ax2.bar(np.arange(3) - 0.18, [pr[n] for _, n in names], 0.36, color=COL[1], label="frozen prediction")
    ax2.bar(np.arange(3) + 0.18, [te["rotation_auroc_O"][n] for _, n in names], 0.36, color=COL[0], label="frozen test")
    ax2.set_xticks(range(3))
    ax2.set_xticklabels([a for a, _ in names])
    ax2.set_ylim(0.4, 1.05)
    ax2.axhline(0.5, color="k", lw=0.6, ls=":")
    ax2.legend(frameon=False, fontsize=6, loc="upper right")
    ax2.set_title("(b) prospective test")
    U, kind = DG.gen5(72001, kappa=4.0, rot=2)
    O = C.orientation_channel(U, 3, 7, "full")
    ax3 = fig.add_subplot(1, 4, 3)
    ax3.imshow(np.clip(U[..., :3] * 0.5 + 0.5, 0, 1))
    ax3.contour(kind == 3, [0.5], colors="w", linewidths=0.8)
    ax3.set_title("(c) G5 lattice (3 coords)")
    ax3.axis("off")
    ax4 = fig.add_subplot(1, 4, 4)
    ax4.imshow(O, cmap="magma")
    ax4.contour(kind == 3, [0.5], colors="c", linewidths=0.8)
    ax4.set_title("(d) channel O")
    ax4.axis("off")
    fig.tight_layout()
    save(fig, "fig_orient")


def fig_test():
    te = load("dmkd_test.json")
    conds = [("G3", "G3 mixed (feature+shuffle+rotation)"), ("G4", "G4 mixed (feature+shuffle+rotation)"), ("G5 $\\kappa$=4", "G5 kappa=4 mixed (feature+shuffle+rotation)")]
    meths = [("DACF (conditional)", "DACF"), ("min-p F,C,O global", "minp FCO global"), ("max(IF, Shekhar)", "max(IF, Shekhar) [KBS stage-2]"), ("contextual LOF", "contextual LOF"),
             ("PatchCore-like F", "F_bank alone (PatchCore-like)")]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
    for a, (lab, cn) in zip(ax, conds):
        s = te["summary"][cn]
        for j, (ml, mk) in enumerate(meths):
            v = [s[mk]["ap"][t] for t in ("feature", "shuffle", "rotation")]
            a.bar(np.arange(3) + (j - 2) * 0.16, v, 0.16, color=COL[j], label=ml)
        a.set_xticks(range(3))
        a.set_xticklabels(["feature", "shuffled", "rotated"])
        a.set_title(lab)
    ax[0].set_ylabel("AP (frozen test, 30 lattices)")
    ax[0].legend(frameon=False, fontsize=6, loc="upper right")
    fig.tight_layout()
    save(fig, "fig_test")


def fig_loco():
    lt = load("dmkd_loco_test.json")
    cats = list(lt["per_category"].keys())
    meths = [("DACF", "DACF"), ("F alone (PatchCore-like)", "F alone (max patch)"), ("P alone (positional)", "P alone (max patch)"), ("G alone (global)", "G alone (global kNN)"),
             ("max-rank(F,C) global", "max-rank (F, C) global [KBS-style]")]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    for a, ty, ttl in ((ax[0], "logical_anomalies", "logical anomalies"), (ax[1], "structural_anomalies", "structural anomalies")):
        for j, (ml, mk) in enumerate(meths):
            a.bar(np.arange(len(cats)) + (j - 2) * 0.16, [lt["per_category"][c]["image_auroc"][mk][ty] for c in cats], 0.16, color=COL[j], label=ml)
        a.set_xticks(range(len(cats)))
        a.set_xticklabels([c.replace("_", "\n") for c in cats], fontsize=6)
        a.set_title("MVTec LOCO AD, " + ttl)
        a.set_ylim(0.4, 1.0)
    ax[0].set_ylabel("image AUROC")
    h, l = ax[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, l, frameon=False, fontsize=6.5, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
    save(fig, "fig_loco")


if __name__ == "__main__":
    which = sys.argv[1:] or ["law", "orient", "test", "loco"]
    for w in which:
        globals()["fig_" + w]()
        print("figure", w)
