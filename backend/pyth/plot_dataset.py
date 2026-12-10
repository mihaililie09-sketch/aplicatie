
#ba victor nu ma injura da chiar nu mai aveam chef sa fac un plotting ahh shi asa ca ts is mostly claude slop


import sys
import numpy as np
import matplotlib.pyplot as plt

from dataset_crst import sigma_at

path = sys.argv[1] if len(sys.argv) > 1 else "dataset.npz"

i = int(sys.argv[2]) if len(sys.argv) > 2 else 3

d = np.load(path, allow_pickle=False)

print(f"\n=== {path} ===")
print(f"{'cheie':<10} {'forma':<16} {'tip':<10}")

for k in d.files:
    print(f"{k:<10} {str(d[k].shape):<16} {str(d[k].dtype):<10}")

n = len(d["n_anom"])

print(f"\n === {path} ===")
print(f"\exemplare: {n}  |  baze: {len(np.unique(d['base_id']))}")
print("câte exemplare cu 0/1/2/3 anomalii:", np.bincount(d["n_anom"]))
print("train / val / test:", np.bincount(d["split"], minlength=3))
print(f"dv_std = {float(d['dv_std']) * 1e6:.2f} µV   sigma_bg = {float(d['sigma_bg'])} S/m")

print(f"\n=== exemplar {i} ===")
print("baza:", d["base_id"][i], "| anomalii:", d["n_anom"][i], "| split:", ["train", "val", "test"][d["split"][i]])
circles = d["anomalies"][i][~np.isnan(d["anomalies"][i][:, 2])]
for cx, cy, r, v in circles:
    print(f"  cerc: centru=({cx:+.2f}, {cy:+.2f})  raza={r:.2f}  sigma={v:.2f} S/m")
print("primele 8 valori din dV [µV]:", np.round(d["dV"][i][:8] * 1e6, 2))

g = np.linspace(-1, 1, 200)
X, Y = np.meshgrid(g, g)
S = sigma_at(np.c_[X.ravel(), Y.ravel()], float(d["sigma_bg"]), d["anomalies"][i]).reshape(X.shape)
S[X ** 2 + Y ** 2 > 1] = np.nan


L = d["mask"].shape[0]
M = np.full((L, L), np.nan)
M[d["mask"]] = d["dV"][i]
M *= 1e6

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
im = ax[0].imshow(S, origin="lower", extent=[-1, 1, -1, 1], cmap="viridis", vmin=0.02, vmax=0.70)
ax[0].set_title(f"S(x, y)  (exemplar {i}, {d['n_anom'][i]} anomalii)")
fig.colorbar(im, ax=ax[0], label="S/m")
v = np.nanmax(np.abs(M)) or 1.0
im = ax[1].imshow(M, cmap="RdBu_r", vmin=-v, vmax=v)
fig.colorbar(im, ax=ax[1], label="µV")
fig.tight_layout()
fig.savefig("visual.png", dpi=110)