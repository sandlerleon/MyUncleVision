# -*- coding: utf-8 -*-
"""Generators for the DMKD study.  Labels: 0 normal, 1 feature anomaly, 2 shuffled exchange (arrangement), 3 patch rotated by 90 degrees (orientation),
4 reflected patch, 5 translated (copied) patch.

G1-G4 are the generators of the earlier study (kbs_study, kbs_stage2, kbs_stage3); `mixed` adds patch operations (rotation, reflection, translation) to any of them on free sites.
G5 is new: a stationary oriented texture whose orientation order is controlled by kappa (von Mises concentration of the spectral direction; kappa = 0 is the isotropic
labyrinth of G4, large kappa gives straight stripes with one orientation per lattice).  `domains=True` gives anomaly-free lattices made of two orientation domains separated
by a straight wall (legitimate structure, used to measure false alarms).
"""
import numpy as np

from . import kbs_stage2 as K2
from . import kbs_stage3 as K3
from . import kbs_study as K

G5_MAP_SEED = 515151


def _free_block(occ, rng, n, b):
    return K._place(occ, rng, lambda: K._block(rng, n, b))


def add_patches(U, kind, rng, op, count, b=6, label=None):
    """apply `count` patch operations of size b x b on free sites (one-site margin to other anomalies)"""
    n = U.shape[0]
    occ = kind > 0
    lab = {"rot90": 3, "flip": 4, "translate": 5}[op] if label is None else label
    done = 0
    for _ in range(count):
        px = _free_block(occ, rng, n, b)
        if px is None:
            break
        y0, x0 = px[:, 0].min(), px[:, 1].min()
        P = U[y0:y0 + b, x0:x0 + b].copy()
        if op == "rot90":
            P = np.rot90(P, k=int(rng.choice([1, 3])))
        elif op == "flip":
            P = P[::-1] if rng.random() < 0.5 else P[:, ::-1]
        elif op == "translate":
            for _t in range(200):
                sy, sx = rng.integers(0, n - b + 1, 2)
                if max(abs(sy - y0), abs(sx - x0)) >= 2 * b and not occ[sy:sy + b, sx:sx + b].any():
                    break
            P = U[sy:sy + b, sx:sx + b].copy()
        U[y0:y0 + b, x0:x0 + b] = P
        kind[y0:y0 + b, x0:x0 + b] = lab
        occ[max(0, y0 - 1):y0 + b + 1, max(0, x0 - 1):x0 + b + 1] = True
        done += 1
    return done


def _oriented_phase(rng, n, wavelength=8.0, bandwidth=0.25, kappa=4.0, theta0=None):
    ky = np.fft.fftfreq(n)[:, None]
    kx = np.fft.fftfreq(n)[None, :]
    kr = np.hypot(ky, kx)
    ang = np.arctan2(ky, kx)
    th = rng.uniform(0, 2 * np.pi) if theta0 is None else theta0
    k0 = 1.0 / wavelength
    filt = np.exp(-0.5 * ((kr - k0) / (bandwidth * k0)) ** 2) * np.exp(kappa * (np.cos(ang - th) - 1.0))
    z = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) * filt)
    return np.angle(z), th


def gen5(seed, n=32, d=16, kappa=4.0, noise=0.08, psi_range=(0.0, 0.6), dpsi=1.2, prev_f=0.015, prev_a=0.04, f_size=(2, 10), a_size=(16, 30),
         rot=1, flip=0, translate=0, shuffle=True, b=6, domains=False, wall_angle=np.pi / 2):
    rng = np.random.default_rng(seed)
    P = np.random.default_rng(G5_MAP_SEED).normal(size=(4, d))
    phi, th = _oriented_phase(rng, n, kappa=kappa)
    if domains:
        phi2, _ = _oriented_phase(rng, n, kappa=kappa, theta0=th + wall_angle)
        a = rng.uniform(0, np.pi)
        yy, xx = np.mgrid[0:n, 0:n]
        side = (np.cos(a) * (xx - n / 2) + np.sin(a) * (yy - n / 2)) > rng.uniform(-n / 6, n / 6)
        phi = np.where(side, phi, phi2)
    g = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * np.exp(-0.5 * (np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None, :]) / (1 / 30.0)) ** 2)))
    g = (g - g.mean()) / (g.std() + 1e-12)
    psi = psi_range[0] + (psi_range[1] - psi_range[0]) * (0.5 + 0.5 * np.tanh(g))
    kind = np.zeros((n, n), int)
    occ = np.zeros((n, n), bool)
    if prev_f > 0:
        target, got, guard = prev_f * n * n, 0, 0
        while got < target and guard < 50 * max(1, n // 32) ** 2:
            guard += 1
            sz = int(rng.integers(f_size[0], f_size[1] + 1))
            px = K._place(occ, rng, lambda: K._blob(rng, n, sz))
            if px is None:
                continue
            occ[px[:, 0], px[:, 1]] = True
            psi[px[:, 0], px[:, 1]] = psi_range[1] + dpsi + rng.uniform(-0.1, 0.1)
            kind[px[:, 0], px[:, 1]] = 1
            got += len(px)
    F = np.stack([np.cos(phi), np.sin(phi), 0.6 * np.cos(psi), 0.6 * np.sin(psi)], -1)
    X = F @ P + rng.normal(0, noise, (n, n, d))
    U = X / np.linalg.norm(X, axis=-1, keepdims=True)
    if shuffle and prev_a > 0:
        _shuffle_exchange(U, kind, occ, rng, n, prev_a, a_size)
    for op, cnt in (("rot90", rot), ("flip", flip), ("translate", translate)):
        if cnt:
            add_patches(U, kind, rng, op, cnt, b)
    if domains:
        return U, kind, side
    return U, kind


def _shuffle_exchange(U, kind, occ, rng, n, prev_a, a_size, min_dist=10):
    target, got, guard = prev_a * n * n, 0, 0
    while got < target and guard < 30 * max(1, n // 32) ** 2:
        guard += 1
        sz = int(rng.integers(a_size[0], a_size[1] + 1))
        r1 = K._place(occ, rng, lambda: K._blob(rng, n, sz))
        if r1 is None:
            continue
        occ[r1[:, 0], r1[:, 1]] = True
        r2 = None
        for _ in range(200):
            c = K._place(occ, rng, lambda: K._blob(rng, n, sz))
            if c is not None and np.hypot(*(c.mean(0) - r1.mean(0))) > min_dist:
                r2 = c
                break
        if r2 is None:
            occ[r1[:, 0], r1[:, 1]] = False
            continue
        occ[r2[:, 0], r2[:, 1]] = True
        v1, v2 = U[r1[:, 0], r1[:, 1]].copy(), U[r2[:, 0], r2[:, 1]].copy()
        U[r1[:, 0], r1[:, 1]] = v2[rng.permutation(sz)]
        U[r2[:, 0], r2[:, 1]] = v1[rng.permutation(sz)]
        kind[r1[:, 0], r1[:, 1]] = 2
        kind[r2[:, 0], r2[:, 1]] = 2
        got += 2 * sz


def mixed(gen, seed, rot=1, flip=0, translate=0, b=6, **kw):
    """generator G1-G4 with shuffled regions plus patch operations on free sites (the patch rng is derived from the seed)"""
    if gen == "G1":
        U, kind = K.gen1(seed, **kw)
    elif gen == "G2":
        U, kind = K.gen2(seed, **kw)[:2]
    elif gen == "G3":
        U, kind = K2.gen3(seed, arr="shuffle", **kw)
    elif gen == "G4":
        U, kind = K3.gen4(seed, arr="shuffle", **kw)
    else:
        raise ValueError(gen)
    rng = np.random.default_rng(10 ** 7 + seed)
    for op, cnt in (("rot90", rot), ("flip", flip), ("translate", translate)):
        if cnt:
            add_patches(U, kind, rng, op, cnt, b)
    return U, kind


def clean(gen, seed, n=32, d=16, **kw):
    """anomaly-free lattice from the same generator (reference set)"""
    if gen == "G1":
        return K.gen1(seed, n=n, d=d, s=0, delta=0, **kw)[0]
    if gen == "G2":
        return K.gen2(seed, n=n, d=d, prev_f=0, prev_a=0, **kw)[0]
    if gen == "G3":
        return K2.gen3(seed, n=n, d=d, prev_f=0, prev_a=0, **kw)[0]
    if gen == "G4":
        return K3.gen4(seed, n=n, d=d, prev_f=0, prev_a=0, **kw)[0]
    if gen == "G5":
        return gen5(seed, n=n, d=d, prev_f=0, prev_a=0, rot=0, shuffle=False, **kw)[0]
    raise ValueError(gen)
