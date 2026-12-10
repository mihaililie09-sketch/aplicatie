#!/usr/bin/env python3













"""
ASTA E SLOPU FACUT DE CLAUDIA
"""













"""
eit_dataset.py -- synthetic training data for a DeepONet that inverts EIT.

Pipeline (one training sample):
    conductivity sigma(x, y) on the unit disk
      -> inject 16 adjacent current patterns (+I / -I on neighbouring electrodes)
      -> solve  div(sigma grad u) = 0  with the Complete Electrode Model (FEM, P1 triangles)
      -> virtual measurements: 13 adjacent-electrode voltage differences per pattern
         (16 patterns x 13 = 208 numbers = branch-net input)
    target  S(x, y) = sigma(x, y)   (evaluated at ANY point -> trunk-net input)

Design follows Abhishek & Strauss, "A DeepONet for inverting the Neumann-to-Dirichlet
operator in EIT" (arXiv 2407.17182): unit-disk domain, homogeneous background,
circular anomalies, 4 samples per conductivity group, input = measurements
RELATIVE to the homogeneous background (dV = V - V_ref).

Only needs numpy + scipy (matplotlib for `preview`).

Usage
-----
    python eit_dataset.py verify                          # physics / numerics checks
    python eit_dataset.py generate --n-base 4000 --out eit_dataset.npz [--workers 4]
    python eit_dataset.py preview  --data eit_dataset.npz --out preview.png
    python eit_dataset.py merge shard0.npz shard1.npz ... --out eit_dataset.npz
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, asdict

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import Delaunay


# ----------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------
@dataclass
class Cfg:
    # --- electrodes / forward model -------------------------------------------------
    n_elec: int = 16            # 16 electrodes -> 16*(16-3) = 208 measurements
    n_boundary: int = 256       # boundary nodes of the mesh (must be a multiple of n_elec)
    coverage: float = 0.5       # fraction of the circumference covered by electrodes
    r_wrist: float = 0.03       # m, physical radius of the cross-section (only enters via z)
    z_contact: float = 0.01     # Ohm*m^2 contact impedance (wet electrode, order of magnitude)
    current: float = 1e-3       # A injected (2D model => per metre of depth, see notes)
    # --- conductivities (S/m) -------------------------------------------------------
    sigma_bg: float = 0.35      # homogeneous background (muscle-like)
    sigma_min: float = 0.02     # lowest anomaly value  (fat / cortical bone)
    sigma_max: float = 0.70     # highest anomaly value (blood)
    min_contrast: float = 0.25  # |sigma_a - bg| >= 25 % of bg, so every anomaly is "visible"
    # --- anomalies (circles, coordinates on the unit disk) ---------------------------
    n_anom_max: int = 3         # variants with 0..n_anom_max anomalies  -> 4 samples / base
    r_min: float = 0.05
    r_max: float = 0.25
    edge_margin: float = 0.01   # anomalies never touch the boundary (as in the paper)
    # --- misc -------------------------------------------------------------------------
    seed: int = 0


# ----------------------------------------------------------------------------------------
# Mesh + FEM forward model (Complete Electrode Model)
# ----------------------------------------------------------------------------------------
def build_mesh(n_b: int):
    """Triangulated unit disk. Nodes 0..n_b-1 are the boundary, at angle 2*pi*k/n_b."""
    h = 2 * np.pi / n_b
    n_rings = int(np.floor(1.0 / h))
    pts = []
    for j in range(n_rings):
        r = 1.0 - j * h
        n = n_b if j == 0 else max(int(round(2 * np.pi * r / h)), 6)
        off = 0.0 if (j == 0 or j % 2 == 0) else 0.5 * 2 * np.pi / n  # stagger odd rings
        th = 2 * np.pi * np.arange(n) / n + off
        pts.append(np.c_[r * np.cos(th), r * np.sin(th)])
    pts.append(np.zeros((1, 2)))
    pts = np.vstack(pts)
    tri = Delaunay(pts).simplices.astype(np.int64)
    # make all triangles counter-clockwise
    x, y = pts[tri, 0], pts[tri, 1]
    a2 = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    flip = a2 < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return pts, tri


class EITModel:
    """2D EIT forward solver, P1 FEM + Complete Electrode Model, adjacent drive."""

    def __init__(self, cfg: Cfg):
        self.cfg = cfg
        L, nb = cfg.n_elec, cfg.n_boundary
        assert nb % L == 0, "n_boundary must be a multiple of n_elec"
        self.L = L
        self.pts, self.tri = build_mesh(nb)
        self.nn, self.ne = len(self.pts), len(self.tri)
        self.N = self.nn + L - 1                     # last electrode potential is pinned to 0
        x, y = self.pts[self.tri, 0], self.pts[self.tri, 1]
        self.centroids = np.c_[x.mean(1), y.mean(1)]

        # ---- element stiffness for sigma = 1 (P1 triangles) ------------------------------
        b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1)
        c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1)
        area = 0.5 * ((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) -
                      (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]))
        self.area = area
        K0 = (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) / (4 * area[:, None, None])
        self.rows = self.tri[:, [0, 0, 0, 1, 1, 1, 2, 2, 2]].ravel()
        self.cols = self.tri[:, [0, 1, 2, 0, 1, 2, 0, 1, 2]].ravel()
        self.vals0 = K0.reshape(self.ne, 9).ravel()

        # ---- electrode (contact impedance) terms, independent of sigma -------------------
        # Weak form on the unit disk:  int sigma grad u.grad v + g * sum_l int_El (u-U_l)(v-V_l)
        #                              = sum_l I_l V_l ,    g = R / z   (2D => radius scales out)
        g = cfg.r_wrist / cfg.z_contact
        self.g = g
        m = int(round(cfg.coverage * nb / L))
        m += m % 2
        assert 2 <= m < nb // L, "electrode coverage out of range"
        self.m = m
        ell = 2 * np.sin(np.pi / nb)                 # boundary edge length
        r_, c_, v_ = [], [], []
        self.elec_nodes = []
        cvec = np.zeros((L, self.nn))                # c_l[i] = int_{E_l} phi_i ds
        for l in range(L):
            kc = l * nb // L                         # electrode l is centred on boundary node kc
            nodes = (kc - m // 2 + np.arange(m + 1)) % nb
            self.elec_nodes.append(nodes)
            a_, b_ = nodes[:-1], nodes[1:]
            for (i, j, val) in ((a_, a_, 2), (a_, b_, 1), (b_, a_, 1), (b_, b_, 2)):
                r_.append(i); c_.append(j); v_.append(np.full(len(i), g * ell / 6 * val))
            np.add.at(cvec[l], a_, ell / 2)
            np.add.at(cvec[l], b_, ell / 2)
            if l < L - 1:                            # electrode unknown (not pinned)
                idx = self.nn + l
                r_.append(np.array([idx])); c_.append(np.array([idx])); v_.append(np.array([g * m * ell]))
                nz = np.nonzero(cvec[l])[0]
                r_.append(nz); c_.append(np.full(len(nz), idx)); v_.append(-g * cvec[l, nz])
                r_.append(np.full(len(nz), idx)); c_.append(nz); v_.append(-g * cvec[l, nz])
        self.A_static = sp.coo_matrix(
            (np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), shape=(self.N, self.N)
        ).tocsc()
        self.elec_len = m * ell
        self.cvec = cvec

        # ---- adjacent drive: pattern k = +I at electrode k, -I at electrode k+1 ------------
        J = np.zeros((L, L))
        for k in range(L):
            J[k, k] += cfg.current
            J[(k + 1) % L, k] -= cfg.current
        self.J = J
        self.rhs = np.zeros((self.N, L))
        self.rhs[self.nn:self.nn + L - 1, :] = J[:L - 1, :]

        # measurement mask [pattern k, adjacent pair m=(m,m+1)] : drop pairs touching k, k+1
        mask = np.ones((L, L), bool)
        for k in range(L):
            for mm in ((k - 1) % L, k, (k + 1) % L):
                mask[k, mm] = False
        self.mask = mask
        self.n_meas = int(mask.sum())               # 16 * 13 = 208

    # ------------------------------------------------------------------------------------
    def solve(self, sigma_elem: np.ndarray):
        """sigma_elem: (n_elements,) S/m.  Returns U (L electrodes x L patterns), zero-mean
        per pattern, and the nodal potentials (n_nodes x L)."""
        vals = np.repeat(sigma_elem, 9) * self.vals0
        K = sp.coo_matrix((vals, (self.rows, self.cols)), shape=(self.N, self.N)).tocsc()
        lu = spla.splu((K + self.A_static).tocsc(), permc_spec="MMD_AT_PLUS_A")
        X = lu.solve(self.rhs)
        U = np.zeros((self.L, self.L))
        U[:self.L - 1, :] = X[self.nn:self.nn + self.L - 1, :]
        shift = U.mean(axis=0, keepdims=True)        # ground condition: sum_l U_l = 0
        return U - shift, X[:self.nn] - shift        # shift electrodes AND nodal field together

    def measure(self, U: np.ndarray) -> np.ndarray:
        """Adjacent voltage differences V[k, m] = U_m - U_{m+1}; returns flat (208,)."""
        Vfull = U - np.roll(U, -1, axis=0)           # [m, k]
        return Vfull.T[self.mask]                    # row-major over (k, m) -> 208

    def forward(self, sigma_elem):
        return self.measure(self.solve(sigma_elem)[0])


# ----------------------------------------------------------------------------------------
# Conductivity model: homogeneous background + circular anomalies
# ----------------------------------------------------------------------------------------
def sigma_at(xy: np.ndarray, bg: float, anomalies: np.ndarray) -> np.ndarray:
    """Ground-truth S(x, y). `anomalies`: (K, 4) rows (cx, cy, r, sigma); NaN rows ignored.
    Later anomalies overwrite earlier ones where they overlap."""
    s = np.full(len(xy), bg, dtype=np.float64)
    for cx, cy, r, v in np.asarray(anomalies, dtype=np.float64):
        if np.isnan(r):
            continue
        s[(xy[:, 0] - cx) ** 2 + (xy[:, 1] - cy) ** 2 < r * r] = v
    return s


def draw_anomalies(cfg: Cfg, base_id: int) -> np.ndarray:
    """The n_anom_max anomalies of one base conductivity (deterministic in (seed, base_id)).
    Variant k uses the first k of them -> 0,1,2,3 nested anomalies."""
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, base_id]))
    out = np.empty((cfg.n_anom_max, 4))
    for a in range(cfg.n_anom_max):
        r = rng.uniform(cfg.r_min, cfg.r_max)
        rc = (1.0 - r - cfg.edge_margin) * np.sqrt(rng.uniform())   # uniform in disk radius 1-r-margin
        th = rng.uniform(0, 2 * np.pi)
        while True:
            v = rng.uniform(cfg.sigma_min, cfg.sigma_max)
            if abs(v - cfg.sigma_bg) >= cfg.min_contrast * cfg.sigma_bg:
                break
        out[a] = (rc * np.cos(th), rc * np.sin(th), r, v)
    return out


def split_of(cfg: Cfg, base_id: int) -> int:
    """0=train 1=val 2=test, decided per BASE so the 4 variants never straddle splits."""
    u = np.random.default_rng(np.random.SeedSequence([cfg.seed, 999, base_id])).random()
    return 0 if u < 0.8 else (1 if u < 0.9 else 2)


# ----------------------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------------------
_MODEL: EITModel | None = None
_VREF: np.ndarray | None = None


def _init_worker(cfg: Cfg):
    global _MODEL, _VREF
    _MODEL = EITModel(cfg)
    _VREF = _MODEL.forward(np.full(_MODEL.ne, cfg.sigma_bg))


def _do_bases(args):
    cfg, base_ids = args
    M, vref = _MODEL, _VREF
    nv = cfg.n_anom_max + 1
    V = np.empty((len(base_ids) * nv, M.n_meas))
    anoms = np.full((len(base_ids) * nv, cfg.n_anom_max, 4), np.nan)
    for ib, b in enumerate(base_ids):
        full = draw_anomalies(cfg, b)
        for k in range(nv):
            s = ib * nv + k
            anoms[s, :k] = full[:k]
            if k == 0:
                V[s] = vref                          # homogeneous background == reference
            else:
                V[s] = M.forward(sigma_at(M.centroids, cfg.sigma_bg, anoms[s]))
    return V, anoms


def generate(cfg: Cfg, start: int, stop: int, workers: int, out: str):
    t0 = time.time()
    model = EITModel(cfg)
    vref = model.forward(np.full(model.ne, cfg.sigma_bg))
    nv = cfg.n_anom_max + 1
    base_ids = list(range(start, stop))
    print(f"mesh: {model.nn} nodes, {model.ne} elements | {len(base_ids)} bases x {nv} variants "
          f"= {len(base_ids) * nv} samples | {model.n_meas} measurements each")

    chunks = [base_ids[i:i + 25] for i in range(0, len(base_ids), 25)]
    results = []
    if workers <= 1:
        _init_worker(cfg)
        for ci, ch in enumerate(chunks):
            results.append(_do_bases((cfg, ch)))
            done = sum(len(c) for c in chunks[:ci + 1])
            el = time.time() - t0
            print(f"  {done}/{len(base_ids)} bases  ({el:.0f}s, ETA {el / done * (len(base_ids) - done):.0f}s)", flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(cfg,)) as ex:
            for ci, r in enumerate(ex.map(_do_bases, [(cfg, c) for c in chunks])):
                results.append(r)
                done = sum(len(c) for c in chunks[:ci + 1])
                el = time.time() - t0
                print(f"  {done}/{len(base_ids)} bases  ({el:.0f}s, ETA {el / done * (len(base_ids) - done):.0f}s)", flush=True)

    V = np.concatenate([r[0] for r in results])
    anoms = np.concatenate([r[1] for r in results])
    base_id = np.repeat(np.array(base_ids, dtype=np.int32), nv)
    n_anom = np.tile(np.arange(nv, dtype=np.int8), len(base_ids))
    split = np.array([split_of(cfg, b) for b in base_ids], dtype=np.int8).repeat(nv)
    save(out, cfg, model, V, vref, anoms, base_id, n_anom, split)
    print(f"saved {out}  ({time.time() - t0:.0f}s total)")


def save(out, cfg, model, V, vref, anoms, base_id, n_anom, split):
    dV = V - vref[None, :]                           # computed in float64, then cast
    tr = split == 0
    dv_std = float(dV[tr & (n_anom > 0)].std()) if (tr & (n_anom > 0)).any() else float(dV.std())
    np.savez_compressed(
        out,
        dV=dV.astype(np.float32),                    # (N, 208)  <- branch-net input (relative)
        V=V.astype(np.float32),                      # (N, 208)  absolute (zero-sum ground)
        V_ref=vref,                                  # (208,)    homogeneous-background measurement
        anomalies=anoms.astype(np.float32),          # (N, 3, 4) cx, cy, r, sigma ; NaN = absent
        sigma_bg=np.float32(cfg.sigma_bg),
        n_anom=n_anom, base_id=base_id, split=split,
        dv_std=np.float32(dv_std),                   # use to normalise dV (train, anomalous samples)
        mask=model.mask,
        elec_angles=2 * np.pi * np.arange(cfg.n_elec) / cfg.n_elec,
        config=np.array(json.dumps(asdict(cfg))),
    )


def merge(files, out):
    parts = [dict(np.load(f, allow_pickle=False)) for f in files]
    cfg = Cfg(**json.loads(str(parts[0]["config"])))
    model = EITModel(cfg)
    cat = lambda k: np.concatenate([p[k] for p in parts])
    anoms, bid, na = cat("anomalies"), cat("base_id"), cat("n_anom")
    V = cat("dV").astype(np.float64) + parts[0]["V_ref"][None, :]   # absolute V = V_ref + dV
    order = np.argsort(bid, kind="stable")
    V, anoms, bid, na = V[order], anoms[order], bid[order], na[order]
    split = np.array([split_of(cfg, b) for b in bid], dtype=np.int8)
    save(out, cfg, model, V, parts[0]["V_ref"], anoms, bid, na, split)
    print(f"merged {len(files)} shards -> {out}: {len(bid)} samples")


# ----------------------------------------------------------------------------------------
# Training-side helpers (optional, but they define what S(x, y) means)
# ----------------------------------------------------------------------------------------
def load_dataset(path):
    d = dict(np.load(path, allow_pickle=False))
    d["config"] = Cfg(**json.loads(str(d["config"])))
    return d


def add_measurement_noise(dV, level, dv_std, rng):
    """Additive Gaussian noise: std = level * dv_std (e.g. level=0.01 -> '1 %' noise).
    Draw fresh noise every epoch -> noise robustness for free."""
    return dV + level * dv_std * rng.standard_normal(dV.shape).astype(dV.dtype)


def sample_training_points(anom, bg, n=1024, rng=None, frac_anom=0.5):
    """(x, y, sigma) points on the unit disk for ONE sample, 50 % inside anomalies and
    50 % background (same trick as the paper; falls back to uniform if there is no anomaly)."""
    rng = rng or np.random.default_rng()
    def uniform_disk(m):
        r, t = np.sqrt(rng.uniform(size=m)), rng.uniform(0, 2 * np.pi, m)
        return np.c_[r * np.cos(t), r * np.sin(t)]
    pts = uniform_disk(n * 8)
    s = sigma_at(pts, bg, anom)
    inside = s != bg
    if inside.sum() < n * frac_anom or (~inside).sum() < n * (1 - frac_anom):
        sel = rng.choice(len(pts), n, replace=False)
    else:
        a = rng.choice(np.nonzero(inside)[0], int(n * frac_anom), replace=False)
        b = rng.choice(np.nonzero(~inside)[0], n - len(a), replace=False)
        sel = np.concatenate([a, b])
    return pts[sel], s[sel]


# ----------------------------------------------------------------------------------------
# Verification
# ----------------------------------------------------------------------------------------
def verify():
    ok_all = True
    def report(name, ok, detail):
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    cfg = Cfg()
    M = EITModel(cfg)

    # 1. mesh sanity ------------------------------------------------------------------
    poly_area = 0.5 * cfg.n_boundary * np.sin(2 * np.pi / cfg.n_boundary)
    p = M.pts[M.tri]
    e = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 0] - p[:, 2]], 1)
    ln = np.linalg.norm(e, axis=2)
    cosA = (ln[:, [2, 0, 1]] ** 2 + ln[:, [0, 1, 2]] ** 2 - ln[:, [1, 2, 0]] ** 2) / (2 * ln[:, [2, 0, 1]] * ln[:, [0, 1, 2]])
    min_angle = np.degrees(np.arccos(np.clip(cosA, -1, 1))).min()
    report("mesh", abs(M.area.sum() - poly_area) < 1e-9 and (M.area > 0).all() and min_angle > 15,
           f"{M.nn} nodes, {M.ne} triangles, area error {abs(M.area.sum() - poly_area):.1e}, "
           f"min angle {min_angle:.1f} deg, element size ~{np.sqrt(M.area.mean() * 2):.3f}")

    # a typical test phantom: two anomalies
    anom = np.array([[0.3, 0.2, 0.15, 0.65], [-0.4, -0.3, 0.10, 0.04]])
    sig = sigma_at(M.centroids, cfg.sigma_bg, anom)
    U, u_nodes = M.solve(sig)

    # 2. current conservation: g * int_El (U_l - u) ds must equal the injected current
    flux = cfg.r_wrist / cfg.z_contact * (U * M.elec_len - M.cvec @ u_nodes)
    err = np.abs(flux - M.J).max() / cfg.current
    report("current conservation (CEM flux == injected I)", err < 1e-9, f"max rel. error {err:.1e}")

    # 3. reciprocity: J_a . U_b == J_b . U_a
    G = M.J.T @ U
    err = np.abs(G - G.T).max() / np.abs(G).max()
    report("reciprocity (symmetric transfer matrix)", err < 1e-10, f"asymmetry {err:.1e}")

    # 4. homogeneous disk vs analytic point-electrode solution -------------------------
    c2 = Cfg(n_boundary=512, coverage=0.125, z_contact=1e-5)    # narrow, nearly perfect electrodes
    M2 = EITModel(c2)
    U2, _ = M2.solve(np.full(M2.ne, c2.sigma_bg))
    L = c2.n_elec
    th = 2 * np.pi * np.arange(L) / L
    zc = np.exp(1j * th)
    errs = []
    for k in (0, 5, 11):
        a, b = k, (k + 1) % L
        far = [m for m in range(L) if m not in (a, b, (a - 1) % L, (b + 1) % L)]
        ana = -(c2.current / (np.pi * c2.sigma_bg)) * (np.log(np.abs(zc[far] - zc[a])) - np.log(np.abs(zc[far] - zc[b])))
        num = U2[far, k]
        d_ana, d_num = ana - ana.mean(), num - num.mean()
        errs.append(np.linalg.norm(d_num - d_ana) / np.linalg.norm(d_ana))
    report("homogeneous disk vs analytic dipole solution", max(errs) < 0.03,
           f"rel. error at remote electrodes {', '.join(f'{x:.2%}' for x in errs)} (finite-width electrodes -> ~1 %)")

    # 5. mesh convergence of the measurement vector --------------------------------------
    dV = {}
    for nb in (128, 256, 512):
        Mx = EITModel(Cfg(n_boundary=nb))
        ref = Mx.forward(np.full(Mx.ne, cfg.sigma_bg))
        dV[nb] = Mx.forward(sigma_at(Mx.centroids, cfg.sigma_bg, anom)) - ref
    e256 = np.linalg.norm(dV[256] - dV[512]) / np.linalg.norm(dV[512])
    e128 = np.linalg.norm(dV[128] - dV[512]) / np.linalg.norm(dV[512])
    report("mesh convergence of dV (default mesh = 256 boundary nodes)", e256 < 0.05,
           f"error vs 512-mesh: 128 -> {e128:.1%}, 256 -> {e256:.1%}")
    small = np.array([[0.5, 0.0, 0.05, 0.65]])                    # smallest allowed anomaly
    dVs = {}
    for nb in (256, 512):
        Mx = EITModel(Cfg(n_boundary=nb))
        ref = Mx.forward(np.full(Mx.ne, cfg.sigma_bg))
        dVs[nb] = Mx.forward(sigma_at(Mx.centroids, cfg.sigma_bg, small)) - ref
    es = np.linalg.norm(dVs[256] - dVs[512]) / np.linalg.norm(dVs[512])
    print(f"       smallest anomaly (r=0.05): 256-mesh vs 512-mesh dV error {es:.1%}")

    # 6. physical sanity: homogeneous scaling & anomaly sign --------------------------------
    base = M.forward(np.full(M.ne, cfg.sigma_bg))
    cond_up = M.forward(sigma_at(M.centroids, cfg.sigma_bg, np.array([[0.0, 0.0, 0.2, 0.7]])))
    cond_dn = M.forward(sigma_at(M.centroids, cfg.sigma_bg, np.array([[0.0, 0.0, 0.2, 0.02]])))
    sym = np.linalg.norm((cond_up - base) + (cond_dn - base)) / max(np.linalg.norm(cond_dn - base), 1e-30)
    opposite = np.dot(cond_up - base, cond_dn - base) < 0
    report("anomaly sign (conductive vs insulating inclusion give opposite dV)", opposite,
           f"corr = {np.dot(cond_up - base, cond_dn - base) / (np.linalg.norm(cond_up - base) * np.linalg.norm(cond_dn - base)):+.3f}")

    # 7. rotation covariance: rotating the phantom by one electrode pitch just shifts the pattern
    rot = 2 * np.pi / cfg.n_elec
    c_, s_ = np.cos(rot), np.sin(rot)
    anom_r = anom.copy()
    anom_r[:, 0] = c_ * anom[:, 0] - s_ * anom[:, 1]
    anom_r[:, 1] = s_ * anom[:, 0] + c_ * anom[:, 1]
    def full_matrix(a):                              # (pattern, pair), NaN-free: masked entries = 0
        F = np.zeros((cfg.n_elec, cfg.n_elec))
        F[M.mask] = M.measure(M.solve(sigma_at(M.centroids, cfg.sigma_bg, a))[0])
        return F
    V0, V1 = full_matrix(anom), full_matrix(anom_r)
    err = np.linalg.norm(np.roll(V0, (1, 1), axis=(0, 1)) - V1) / np.linalg.norm(V0)
    report("rotation by one electrode pitch == cyclic shift of patterns", err < 0.08,
           f"residual {err:.1%} (mesh is not exactly rotation-symmetric; <1 % is good)")

    # 8. solver speed ----------------------------------------------------------------------
    t = time.time()
    for _ in range(10):
        M.forward(sig)
    per = (time.time() - t) / 10
    print(f"       solve time: {per * 1e3:.1f} ms per sample (16 current patterns each)")
    print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
    return ok_all


# ----------------------------------------------------------------------------------------
# Preview figure
# ----------------------------------------------------------------------------------------
def preview(path, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = load_dataset(path)
    cfg: Cfg = d["config"]
    M = EITModel(cfg)
    L = cfg.n_elec
    nv = cfg.n_anom_max + 1
    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(3, nv + 1, width_ratios=[1.25] + [1] * nv, hspace=0.35, wspace=0.3)

    # mesh + electrodes
    ax = fig.add_subplot(gs[0, 0])
    ax.triplot(M.pts[:, 0], M.pts[:, 1], M.tri, lw=0.15, color="0.5")
    for l, nodes in enumerate(M.elec_nodes):
        q = M.pts[nodes]
        ax.plot(q[:, 0] * 1.04, q[:, 1] * 1.04, lw=3.5, color="tab:red", solid_capstyle="butt")
        ax.text(1.14 * np.cos(2 * np.pi * l / L), 1.14 * np.sin(2 * np.pi * l / L), str(l + 1), ha="center", va="center", fontsize=8)
    ax.set_aspect("equal"); ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25); ax.axis("off")
    ax.set_title(f"FEM mesh ({M.nn} nodes) + {L} electrodes", fontsize=10)

    # four variants of the same base conductivity
    gx = np.linspace(-1, 1, 160)
    XX, YY = np.meshgrid(gx, gx)
    xy = np.c_[XX.ravel(), YY.ravel()]
    inside = (XX ** 2 + YY ** 2) <= 1
    base_pick = int(np.unique(d["base_id"])[min(3, len(np.unique(d["base_id"])) - 1)])
    idx = np.nonzero(d["base_id"] == base_pick)[0]
    vmax = np.nanmax(np.abs(d["dV"][idx])) or 1.0
    for j, s in enumerate(idx):
        ax = fig.add_subplot(gs[0, j + 1])
        S = sigma_at(xy, float(d["sigma_bg"]), d["anomalies"][s]).reshape(XX.shape)
        S[~inside] = np.nan
        im = ax.imshow(S, origin="lower", extent=[-1, 1, -1, 1], cmap="viridis", vmin=cfg.sigma_min, vmax=cfg.sigma_max)
        ax.set_title(f"S(x,y), {int(d['n_anom'][s])} anomalies", fontsize=10); ax.axis("off")
        ax = fig.add_subplot(gs[1, j + 1])
        Mat = np.full((L, L), np.nan)
        Mat[M.mask] = d["dV"][s]
        # column m = adjacent pair (m, m+1), row = injection pattern
        im2 = ax.imshow(Mat * 1e3, cmap="RdBu_r", vmin=-vmax * 1e3, vmax=vmax * 1e3, aspect="auto")
        ax.set_title("dV [mV]  (rows: pattern, cols: pair)", fontsize=9)
        ax.set_xlabel("voltage pair"); ax.set_ylabel("injection pattern")
    cax = fig.add_axes([0.915, 0.67, 0.01, 0.2]); fig.colorbar(im, cax=cax, label="S/m")

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(d["V_ref"] * 1e3, lw=0.8)
    ax.set_title("V_ref: homogeneous background (208 values)", fontsize=10)
    ax.set_xlabel("measurement index"); ax.set_ylabel("mV")

    # statistics
    ax = fig.add_subplot(gs[2, 0])
    rms = np.sqrt((d["dV"].astype(np.float64) ** 2).mean(1))
    for k in range(nv):
        r = rms[d["n_anom"] == k] * 1e3
        if k == 0:
            continue
        ax.hist(r, bins=60, alpha=0.55, label=f"{k} anomal{'y' if k == 1 else 'ies'}", histtype="stepfilled")
    ax.set_xscale("log") if (rms > 0).any() else None
    ax.set_title("RMS of dV per sample", fontsize=10); ax.set_xlabel("mV"); ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[2, 1:3])
    Sx = d["anomalies"][d["n_anom"] > 0].reshape(-1, 4)
    Sx = Sx[~np.isnan(Sx[:, 2])]
    ax.hist(Sx[:, 3], bins=40, color="tab:green", alpha=0.8)
    ax.axvline(float(d["sigma_bg"]), color="k", ls="--", label="background")
    ax.set_title("anomaly conductivities [S/m]", fontsize=10); ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[2, 3:])
    ax.hist(Sx[:, 2], bins=40, color="tab:orange", alpha=0.8)
    ax.set_title("anomaly radii (unit-disk coordinates)", fontsize=10)
    fig.suptitle(f"EIT dataset preview  |  {len(d['n_anom'])} samples  |  input = dV (208), target = S(x,y)", fontsize=13)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print("saved", out)


# ----------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--n-base", type=int, default=4000, help="number of base conductivities (x4 variants)")
    g.add_argument("--start", type=int, default=None)
    g.add_argument("--stop", type=int, default=None)
    g.add_argument("--workers", type=int, default=1)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", default="eit_dataset.npz")
    for f, v in Cfg.__dataclass_fields__.items():
        if f == "seed":
            continue
        g.add_argument("--" + f.replace("_", "-"), type=type(v.default), default=v.default)
    sub.add_parser("verify")
    p = sub.add_parser("preview"); p.add_argument("--data", required=True); p.add_argument("--out", default="preview.png")
    m = sub.add_parser("merge"); m.add_argument("files", nargs="+"); m.add_argument("--out", default="eit_dataset.npz")
    a = ap.parse_args()

    if a.cmd == "verify":
        sys.exit(0 if verify() else 1)
    elif a.cmd == "preview":
        preview(a.data, a.out)
    elif a.cmd == "merge":
        merge(a.files, a.out)
    else:
        cfg = Cfg(**{f: getattr(a, f) for f in Cfg.__dataclass_fields__})
        start = 0 if a.start is None else a.start
        stop = a.n_base if a.stop is None else a.stop
        generate(cfg, start, stop, a.workers, a.out)


if __name__ == "__main__":
    main()