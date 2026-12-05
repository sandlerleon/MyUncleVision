# -*- coding: utf-8 -*-
"""Detectability theory for structured anomalies (DMKD study).

Model.  Sites i carry embeddings x_i in R^d.  Under the null, the d coordinates are independent copies of a zero-mean stationary Gaussian field with covariance
    K(i, j) = s2 * rho(dist(i, j)) + nug * [i == j]                               (signal variance s2, correlation function rho, nugget / noise variance nug)
on an arbitrary graph whose sites have positions (lattice or point cloud).  A contrast statistic with weights w_ij (sum_j w_ij = 1, j in the neighbourhood N(i)) is
    S_i = || x_i - sum_j w_ij x_j ||^2 .
An arrangement anomaly moves embeddings: site i shows the embedding generated at source position src(i) (src = identity on normal sites).

Theorem 1 (contextual detectability law).  S_i = v_i * chi2_d exactly, with
    v_i = K(src i, src i) - 2 sum_j w_ij K(src i, src j) + sum_jl w_ij w_il K(src j, src l)
(the per-coordinate variance of the contrast evaluated at the source positions).  For an anomalous site a and an independent normal site n,
    P(S_a > S_n) = F_{d,d}(v_a / v_n)                                          (F_{d,d}: CDF of the F distribution with (d, d) degrees of freedom).
Consequences: (i) the ratio lambda = v_a / v_n is the only quantity that matters, and lambda = 1 (chance) both for a white field (rho(h) = 0 for h >= 1) and for a perfectly
smooth field (rho == 1): arrangement detectability is non-monotone in the correlation length; (ii) for fixed lambda > 1, AUROC -> 1 as d grows, with Bhattacharyya
coefficient BC = (2 sqrt(lambda) / (1 + lambda))^(d/2); (iii) the nugget enters both variances equally and pushes lambda towards 1.

For anisotropic coordinates (covariance Sigma across the d coordinates instead of identity) S is a weighted chi-square; the Satterthwaite effective dimension
    d_eff = (tr Sigma)^2 / tr(Sigma^2)
replaces d (approximation).

Proposition (complementarity budget).  Let the alternative be the mixture P1 = pi P_F + (1 - pi) P_C on (F, C) where type-F anomalies change only the law of F and type-C only the
law of C, and F, C independent under the null.  Then with a = TV(P0^F, P_F^F), b = TV(P0^C, P_C^C):
    Delta_F = pi a,  Delta_C = (1 - pi) b,  Delta_FC <= pi a + (1 - pi) b,
so the complementarity gain  Gamma = Delta_FC - max(Delta_F, Delta_C) <= min(pi a, (1 - pi) b), with equality when the two alternatives have disjoint supports.

Orientation.  With the Di Zenzo structure tensor J of the embedding field and its doubled-angle representation z = (J_xx - J_yy) + 2i J_xy, a 90-degree rotation of a patch maps z to -z
at interior sites.  For the orientation-consistency statistic X_i = Re(z_i conj(z_ctx)) / (tr J_i tr J_ctx) (normal: X; rotated interior: -X'), the plug-in prediction of the AUROC
of O = -X from anomaly-free data alone is P(X + X' > 0) for independent draws X, X' of the null law; it is 1/2 whenever the null law of X is symmetric about 0, in particular when
the orientation field has no order at the context scale.
"""
import numpy as np
from scipy import stats


# ------------------------------------------------------------------ Theorem 1
def contrast_variance(src, nbrs, weights, cov, nugget):
    """per-coordinate variance of x_i - sum_j w_ij x_j for every site i.

    src     (N,) index of the source site whose embedding is shown at each site (identity for normal sites)
    nbrs    list of index arrays (neighbours of each site, as site indices)
    weights list of weight arrays (same shapes, summing to 1)
    cov     function (a, b) -> signal covariance between source sites a and b (index arrays, broadcasting)
    nugget  noise variance; noise travels with the embedding, so it is added when two sources coincide
    """
    N = len(src)
    v = np.empty(N)
    for i in range(N):
        j = nbrs[i]
        w = weights[i]
        si, sj = src[i], src[j]
        k_ii = cov(np.array([si]), np.array([si]))[0] + nugget
        k_ij = cov(np.full(len(sj), si), sj) + nugget * (sj == si)
        k_jl = cov(sj[:, None], sj[None, :]) + nugget * (sj[:, None] == sj[None, :])
        v[i] = k_ii - 2 * w @ k_ij + w @ k_jl @ w
    return v


def auroc_pair(lam, d):
    """P(S_a > S_n) for S_a = v_a chi2_d, S_n = v_n chi2_d independent, lam = v_a / v_n"""
    return stats.f.cdf(np.asarray(lam, float), d, d)


def predicted_auroc(v, is_anom, d, max_pairs=200000, seed=0):
    """mean over (anomalous, normal) pairs of F_{d,d}(v_a / v_n)"""
    va, vn = v[is_anom], v[~is_anom]
    if len(va) == 0 or len(vn) == 0:
        return np.nan
    rng = np.random.default_rng(seed)
    a = rng.choice(va, max_pairs)
    n = rng.choice(vn, max_pairs)
    return float(np.mean(auroc_pair(a / n, d)))


def bhattacharyya(lam, d):
    lam = np.asarray(lam, float)
    return (2 * np.sqrt(lam) / (1 + lam)) ** (d / 2.0)


def bayes_error_bounds(lam, d):
    """equal-prior Bayes error bounds from the Bhattacharyya coefficient of N(0, v_n I_d) vs N(0, v_a I_d): 1/2 (1 - sqrt(1 - BC^2)) <= R* <= BC / 2"""
    bc = bhattacharyya(lam, d)
    return 0.5 * (1 - np.sqrt(1 - bc ** 2)), 0.5 * bc


def lambda_critical(d, target=0.9):
    """smallest variance ratio for which a single contrast reaches AUROC = target: F_{d,d}^{-1}(target)"""
    return float(stats.f.ppf(target, d, d))


def d_eff(cov):
    ev = np.linalg.eigvalsh(cov)
    ev = np.clip(ev, 0, None)
    return float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-300))


# ------------------------------------------------------------------ kernels
def gaussian_filter_kernel(ell, s2=1.0):
    """correlation of white noise smoothed by a Gaussian of SD ell: rho(h) = exp(-h^2 / (4 ell^2))"""
    if ell <= 0:
        return lambda h: s2 * (np.asarray(h) == 0).astype(float)
    return lambda h: s2 * np.exp(-np.asarray(h, float) ** 2 / (4.0 * ell ** 2))


# ------------------------------------------------------------------ complementarity budget
def tv_hist(x0, x1, bins):
    """total-variation distance between two samples on common bins (1-D or 2-D)"""
    if x0.ndim == 1:
        h0, e = np.histogram(x0, bins=bins)
        h1, _ = np.histogram(x1, bins=e)
    else:
        h0, ex, ey = np.histogram2d(x0[:, 0], x0[:, 1], bins=bins)
        h1, _, _ = np.histogram2d(x1[:, 0], x1[:, 1], bins=[ex, ey])
    p0 = h0 / max(h0.sum(), 1)
    p1 = h1 / max(h1.sum(), 1)
    return float(0.5 * np.abs(p0 - p1).sum())


def complementarity(f0, c0, f1, c1, bins=12):
    """score-level estimates Delta_F, Delta_C, Delta_FC and Gamma = Delta_FC - max(Delta_F, Delta_C).  Inputs: channel scores of normal (0) and anomalous (1) sites,
    transformed to normal-reference ranks (so that common quantile bins are used)."""
    edges = np.linspace(0, 1, bins + 1)
    dF = tv_hist(f0, f1, edges)
    dC = tv_hist(c0, c1, edges)
    dFC = tv_hist(np.c_[f0, c0], np.c_[f1, c1], [edges, edges])
    return dict(dF=dF, dC=dC, dFC=dFC, gamma=dFC - max(dF, dC))


# ------------------------------------------------------------------ orientation plug-in prediction
def orientation_auroc_from_null(x_null, n=200000, seed=0):
    """plug-in AUROC of O = -X for a 90-degree rotated interior (O_rot = X') from null draws X: P(X + X' > 0)"""
    x = np.asarray(x_null, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    a = rng.choice(x, n)
    b = rng.choice(x, n)
    s = a + b
    return float(np.mean(s > 0) + 0.5 * np.mean(s == 0))
