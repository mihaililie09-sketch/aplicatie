#for any conductivity S(x, y) --> 208 voltaje (16 electrozi)

from __future__ import annotations

import argparse, json, sys, time, types
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from dataclasses import dataclass, asdict

@dataclass
class Cfg:

    #---electrozi---
    n_electrodes: int = 16
    n_boundary: int = 256
    coverage: float = 0.5
    r_wrist: float = 0.33 
    z_contact: float = 0.01 # Ohm*m^2 contact impedance
    current: float = 1e-3 

    #---conductivitati---
    sigma_bg: float = 0.35
    sigma_min: float = 0.02
    sigma_max: float = 0.7

    min_contrast: float = 0.25 # |sigma_a - bg| >= 25 % of bg

    n_anomaly_max: int = 3

    r_min: float = 0.05
    r_max: float = 0.25

    edge_margin: float = 0.01 #anomaliile nu ating peretii

    seed: int = 0


def sigma_at(xy: np.ndarray, bg: float, anomalies: np.ndarray) -> np.ndarray:
    #Ground-truth S(x, y). `anomalies`: (K, 4) rows (cx, cy, r, sigma);
    s= np.full(len(xy), bg, dtype=np.float64)

    for cx, cy, r, v in anomalies:
        if(np.isnan(v)):
            continue
        s[(xy[:, 0] - cx) ** 2 + (xy[:, 1] - cy) ** 2 < r * r] = v
    return s

class GridModel:
    def __init__(self, cfg:Cfg, n_grid = 64, ring_cells = 2.0, sigma_output_ratio=1e-6, eps=1e-8, backend="scipy"):
        self.cfg, self.N, self.backend=cfg, n_grid, backend
        N, L = n_grid, cfg.n_electrodes
        self.dx = dx = 2.0/N
        self.eps = eps
        self.s_output = cfg.sigma_bg * sigma_output_ratio

        xc = -1.0 + (np.arange(N) + 0.5) * dx
        X, Y = np.meshgrid(xc, xc)

        self.X, self.Y = X.ravel(), Y.ravel()
        self.XY = np.c_[self.X, self.Y]

        r = np.hypot(self.X, self.Y)
        self.inside = r < 1.0

        th = np.mod(np.arctan2(self.Y, self.X), 2*np.pi)
        half = cfg.coverage * np.pi / L
        self.electrodes = []

        for l in range(L):
            dth = np.abs((th - 2 * np.pi * l / L + np.pi) % (2 * np.pi) - np.pi)
            self.electrodes.append(np.nonzero(self.inside & (r > 1.0 - ring_cells *dx) & (dth < half))[0])

        B = np.zeros((N*N, L))
        for k in range(L):
            a, b = self.electrodes[k], self.electrodes[(k+1)%L]
            B[a, k] += cfg.current / len(a)
            B[b, k] -= cfg.current / len(b)

        self.B = B

        mask = np.ones((L, L), bool)
        for k in range(L):
            for m in ((k - 1) % L, k, (k + 1) % L):
                mask[k, m] = False

        self.mask = mask
        self._fp = None

    def _electrode_potentials(self, P):
        U = np.stack([P[e].mean(axis=0) for e in self.electrodes])   # (electrod si pattern)
        return U - U.mean(axis=0, keepdims=True)

    """
    def sigma_cells(self, anomalies):
            s = sigma_at(self.XY, self.cfg.sigma_bg, anomalies)
            return np.where(self.inside, s, self.s_output)
    """
    
    def solve_scipy(self, sigma):
        N, dx = self.N, self.dx
        S = sigma.reshape(N, N)
        idx = np.arange(N*N).reshape(N, N)

        a, b = S[:, :-1], S[:, 1:]
        ch, ih, jh = 2 * a * b / (a + b), idx[:, :-1].ravel(), idx[:, 1:].ravel()
        a, b = S[:-1, :], S[1:, :]
        cv, iv, jv = 2 * a * b / (a + b), idx[:-1, :].ravel(), idx[1:, :].ravel()

        i = np.concatenate([ih, iv])
        j = np.concatenate([jh, jv])
        c = np.concatenate([ch.ravel(), cv.ravel()])

        diagonal = np.zeros(N*N, dtype=np.float64)

        np.add.at(diagonal, i, c)
        np.add.at(diagonal, j, c)

        diagonal += self.eps * dx * dx

        A = sp.coo_matrix((np.concatenate([-c, -c, diagonal]), (np.concatenate([i, j, np.arange(N*N)]), np.concatenate([j, i, np.arange(N*N)]))), shape=(N*N, N*N)).tocsc()
        P = spla.splu(A).solve(self.B)

        return self._electrode_potentials(P)

    def forward(self, anomalies):
        sigma = np.where(self.inside, sigma_at(self.XY, self.cfg.sigma_bg, anomalies), self.s_output)

        U = self.solve_scipy(sigma)
        
        return (U - np.roll(U, -1, axis = 0)).T[self.mask]

def draw_anomalies(cfg:Cfg, base_id: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, base_id]))
    out = np.empty((cfg.n_anomaly_max, 4))
    for a in range(cfg.n_anomaly_max):
        r = rng.uniform(cfg.r_min, cfg.r_max)
        rc = (1.0 -r - cfg.edge_margin) * np.sqrt(rng.uniform(0, 1))
        th = rng.uniform(0, 2 * np.pi)

        while True:
            v = rng.uniform(cfg.sigma_min, cfg.sigma_max)
            if(abs(v - cfg.sigma_bg) >= cfg.min_contrast * cfg.sigma_bg):
                break

        out[a] = (rc * np.cos(th), rc * np.sin(th), r, v)

    return out
    
def split_of(cfg: Cfg, base_id: int) -> int:
    #0 = train 1 = val 2 = test
    u = np.random.default_rng(np.random.SeedSequence([cfg.seed, 999, base_id])).random()
    return 0 if u < 0.8 else (1 if u < 0.9 else 2)

def build_dataset(cfg:Cfg, n_base: int, model: GridModel) -> dict:
    nv = cfg.n_anomaly_max + 1
    v_ref = model.forward(np.empty((0, 4)))
    V = np.empty((n_base * nv, int(model.mask.sum())))
    anoms = np.full((n_base * nv, cfg.n_anomaly_max, 4), np.nan)
    for b in range(n_base):
        circles = draw_anomalies(cfg, b)
        for k in range(nv):
            s = b * nv + k
            anoms[s, :k] = circles[:k]
            if (k == 0):
                V[s] = v_ref
            else:
                V[s] = model.forward(anoms[s])

            if (b + 1) % 200 == 0:
                print(f"  {b + 1}/{n_base} baze", flush=True)

    base_id = np.repeat(np.arange(n_base, dtype=np.int32), nv)
    n_anom = np.tile(np.arange(nv, dtype=np.int8), n_base)


    split = np.array([split_of(cfg, b) for b in range(n_base)], dtype=np.int8).repeat(nv)
    dV = V - v_ref[None, :]

    sel = ((split == 0) & (n_anom > 0))
    return dict(
        dV = dV.astype(np.float32),
        V = V.astype(np.float32),
        V_ref = v_ref.astype(np.float32),
        anomalies = anoms.astype(np.float32),
        sigma_bg = np.float32(cfg.sigma_bg),
        n_anom = n_anom,
        base_id = base_id,
        split = split.astype(np.int8),
        dv_std = np.float32(dV[sel].std()),
        mask=model.mask,
        config=np.array(json.dumps(asdict(cfg)))
    )


def load_dataset(path: str) -> dict:
    return dict(np.load(path, allow_pickle=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "generate":
        n_base = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
        out = sys.argv[3] if len(sys.argv) > 3 else "dataset.npz"
        cfg = Cfg()
        d = build_dataset(cfg, n_base, GridModel(cfg))
        np.savez_compressed(out, **d)
