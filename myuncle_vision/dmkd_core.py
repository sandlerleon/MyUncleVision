# -*- coding: utf-8 -*-
"""Channels, calibration and fusion for the DMKD study (structured embedding lattices, one-class setting with a reference set of anomaly-free lattices).

Channels (higher = more anomalous)
    F  feature rarity     : mean distance of u_i to its k nearest reference embeddings (position-free; PatchCore-like), or an isolation forest fitted on the lattice itself
    C  contextual contrast: S_i = || u_i - mean_{N8(i)} u_j ||  (spatial outlier statistic of Shekhar et al.; any weighted graph in dmkd_e1)
    O  orientation        : orientation inconsistency between the local Di Zenzo structure tensor of the embedding field and the tensor of its surrounding annulus,
                            O_i = - Re(z_i conj(z_ctx)) / (tr J_i tr J_ctx),  z = (J_xx - J_yy) + 2i J_xy ;  variant 'halfmin' takes the minimum over the four half-annuli
                            (N, S, E, W), so that a straight wall between orientation domains is not flagged.

Calibration
    'global'      p_k(i) = upper-tail empirical p-value of s_k(i) among all reference sites
    'conditional' (Mondrian-type) the score is first standardised by the median and MAD of the reference sites of the same context stratum, then compared with the pooled
                  standardised reference scores; the context z_i is the local median (15 x 15) of the contextual contrast, cut into quantile strata of the reference.

Fusion of calibrated channel p-values
    minp    m_i = min_k p_k(i)  (ranking identical to max of reference ranks and to Bonferroni)
    dacf    -log p_joint, p_joint(i) = P0(min_k P_k <= m_i) estimated on a held-out half of the reference (dependence-aware; monotone in m_i when estimated globally,
            hence the same ranking as minp; it changes the calibration of thresholds, not the ranking)
    fisher  sum_k -2 log p_k ;  cauchy  sum_k tan((0.5 - p_k) pi) / K  (Liu and Xie 2020) ;  indep_p  1 - (1 - m)^K (independence) ;  bonferroni_p  K m
"""
import numpy as np
from scipy import ndimage as ndi
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from . import gating as G


# ------------------------------------------------------------------ channels
def neighbor_mean(U):
    s = np.zeros(U.shape)
    n = np.zeros(U.shape[:2])
    v = np.ones(U.shape[:2])
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            s += G._shift(U, dy, dx, 0.0)
            n += G._shift(v, dy, dx, 0.0)
    return s / np.maximum(n, 1)[..., None]


def contrast(U):
    return np.linalg.norm(U - neighbor_mean(U), axis=-1)


def structure_tensor(U, smooth=1):
    gy, gx = np.gradient(U, axis=(0, 1))
    J = np.stack([(gx * gx).sum(-1), (gy * gy).sum(-1), (gx * gy).sum(-1)], -1)
    if smooth:
        J = ndi.uniform_filter(J, size=(2 * smooth + 1, 2 * smooth + 1, 1), mode="nearest")
    return J


def _box_sum(a, y0, y1, x0, x1):
    """sum of a over the offsets dy in [y0, y1], dx in [x0, x1] (zero outside the lattice)"""
    out = np.zeros_like(a)
    for dy in range(y0, y1 + 1):
        for dx in range(x0, x1 + 1):
            out += G._shift(a, dy, dx, 0.0)
    return out


def orientation_channel(U, r_in=4, r_out=8, variant="halfmin", smooth=1, return_x=False):
    J = structure_tensor(U, smooth)
    zr, zi, T = J[..., 0] - J[..., 1], 2 * J[..., 2], J[..., 0] + J[..., 1]
    A = np.stack([zr, zi, T], -1)
    tot = _box_sum(A, -r_out, r_out, -r_out, r_out) - _box_sum(A, -r_in, r_in, -r_in, r_in)
    if variant == "full":
        ctxs = [tot]
    else:
        # four half-annuli: north (dy < 0), south, west, east
        ctxs = [_box_sum(A, -r_out, -r_in - 1, -r_out, r_out), _box_sum(A, r_in + 1, r_out, -r_out, r_out),
                _box_sum(A, -r_out, r_out, -r_out, -r_in - 1), _box_sum(A, -r_out, r_out, r_in + 1, r_out)]
    xs = []
    for c in ctxs:
        x = (zr * c[..., 0] + zi * c[..., 1]) / (T * c[..., 2] + 1e-12)
        xs.append(np.where(c[..., 2] > 0, x, np.nan))
    X = np.nanmax(np.stack(xs), 0) if len(xs) > 1 else xs[0]      # O = -X; the min over contexts of O is minus the max of X
    X = np.nan_to_num(X, nan=0.0)
    return (-X, X) if return_x else -X


def knn_rarity(U, bank_nn, k=5):
    flat = U.reshape(-1, U.shape[-1])
    d, _ = bank_nn.kneighbors(flat, n_neighbors=k)
    return d.mean(1).reshape(U.shape[:2])


def within_iforest(U, seed=0):
    flat = U.reshape(-1, U.shape[-1])
    return -IsolationForest(n_estimators=100, random_state=seed).fit(flat).score_samples(flat).reshape(U.shape[:2])


def context_level(U, w=15):
    """label-free background descriptor: local median of the contextual contrast over a w x w window"""
    return ndi.median_filter(contrast(U), size=w, mode="reflect")


# ------------------------------------------------------------------ baselines on site descriptors
def ctx_features(U):
    return np.concatenate([U, neighbor_mean(U)], -1)


def jet_features(U):
    gy, gx = np.gradient(U, axis=(0, 1))
    return np.concatenate([U, gx, gy], -1)


class ECOD:
    """ECOD tail score (Li et al. 2022), fitted on reference descriptors and applied to new ones.  COPOD's score has the same form (sum of negative log empirical
    tail probabilities with skewness-based tail selection), so it is not run separately."""

    def fit(self, X):
        self.S = np.sort(X, 0)
        self.n = len(X)
        m, s = X.mean(0), X.std(0) + 1e-12
        self.skew = (((X - m) / s) ** 3).mean(0)
        return self

    def score(self, X):
        n = self.n
        left = np.empty_like(X, dtype=float)
        right = np.empty_like(X, dtype=float)
        for j in range(X.shape[1]):
            left[:, j] = (np.searchsorted(self.S[:, j], X[:, j], side="right") + 1) / (n + 1)
            right[:, j] = (n - np.searchsorted(self.S[:, j], X[:, j], side="left") + 1) / (n + 1)
        ol, orr = -np.log(left).sum(1), -np.log(right).sum(1)
        oa = np.where(self.skew < 0, -np.log(left), -np.log(right)).sum(1)
        return np.maximum(np.maximum(ol, orr), oa)


def fit_site_model(kind, Xref, seed=0):
    if kind == "ecod":
        return ECOD().fit(Xref)
    if kind == "iforest":
        return IsolationForest(n_estimators=200, random_state=seed).fit(Xref)
    if kind == "lof":
        return LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Xref)
    raise ValueError(kind)


def site_model_score(model, X):
    if isinstance(model, ECOD):
        return model.score(X)
    return -model.score_samples(X)


# ------------------------------------------------------------------ calibration
class Calibrator:
    """empirical p-values of one channel against reference sites, globally or conditionally on context strata"""

    def __init__(self, ref_scores, ref_ctx=None, n_strata=5, mode="global"):
        s = np.asarray(ref_scores, float).ravel()
        self.mode = mode
        if mode == "conditional":
            z = np.asarray(ref_ctx, float).ravel()
            self.edges = np.quantile(z, np.linspace(0, 1, n_strata + 1)[1:-1])
            st = np.searchsorted(self.edges, z)
            self.med = np.array([np.median(s[st == q]) for q in range(n_strata)])
            self.mad = np.array([1.4826 * np.median(np.abs(s[st == q] - self.med[q])) + 1e-9 for q in range(n_strata)])
            s = (s - self.med[st]) / self.mad[st]
        self.ref = np.sort(s)

    def standardise(self, scores, ctx=None):
        s = np.asarray(scores, float)
        if self.mode == "conditional":
            st = np.searchsorted(self.edges, np.asarray(ctx, float))
            s = (s - self.med[st]) / self.mad[st]
        return s

    def pvalue(self, scores, ctx=None):
        s = self.standardise(scores, ctx)
        n = len(self.ref)
        ge = n - np.searchsorted(self.ref, s, side="left")
        return (1.0 + ge) / (n + 1.0)


# ------------------------------------------------------------------ fusion
def fuse(P, rule, null_min=None):
    """P: array (K, ...) of channel p-values.  Returns a score (higher = more anomalous)."""
    P = np.clip(np.asarray(P, float), 1e-300, 1.0)
    K = P.shape[0]
    m = P.min(0)
    if rule == "minp":
        return -np.log(m)
    if rule == "dacf":
        nm = np.sort(np.asarray(null_min, float).ravel())
        pj = (1.0 + np.searchsorted(nm, m, side="right")) / (len(nm) + 1.0)
        return -np.log(pj)
    if rule == "bonferroni_p":
        return np.minimum(1.0, K * m)
    if rule == "indep_p":
        return 1 - (1 - m) ** K
    if rule == "fisher":
        return (-2 * np.log(P)).sum(0)
    if rule == "cauchy":
        return np.tan((0.5 - np.clip(P, 1e-15, 1 - 1e-15)) * np.pi).mean(0)
    if rule == "product":
        return -np.log(P).sum(0)          # OR rule of the earlier study on reference ranks: 1 - prod(1 - rank) = 1 - prod(p)  (same ranking as Fisher)
    raise ValueError(rule)


def dacf_pvalue(P, null_min):
    m = np.clip(np.asarray(P, float), 1e-300, 1).min(0)
    nm = np.sort(np.asarray(null_min, float).ravel())
    return (1.0 + np.searchsorted(nm, m, side="right")) / (len(nm) + 1.0)
