import numpy as np

from dataset_crst import Cfg, GridModel, sigma_at

data = np.load("dataset.npz")

cfg = Cfg()
model = GridModel(cfg)

dV = data["dV"]
n_anom = data["n_anom"]
base_id = data["base_id"]
split = data["split"]

trunk = model.XY[model.inside]

print("Trunk shape:", trunk.shape)

n_samples = len(dV)

sigma_targets = np.empty(
    (n_samples, len(trunk)),
    dtype=np.float32
)

for i in range(n_samples):
    k = int(n_anom[i])

    active_anomalies = data["anomalies"][i, :k, :]

    sigma = sigma_at(
        model.XY,
        float(data["sigma_bg"]),
        active_anomalies
    )

    sigma_targets[i] = sigma[model.inside]

print("Target shape:", sigma_targets.shape)

train_mask = split == 0
val_mask = split == 1
test_mask = split == 2

branch_mean = dV[train_mask].mean(axis=0)
branch_std = dV[train_mask].std(axis=0)

branch_std = np.maximum(branch_std, 1e-12)

branch_normalized = (
    dV - branch_mean
) / branch_std

sigma_min = cfg.sigma_min
sigma_max = cfg.sigma_max

target_normalized = (
    sigma_targets - sigma_min
) / (sigma_max - sigma_min)


np.savez_compressed(
    "deeponet_dataset.npz",

    branch=branch_normalized.astype(np.float32),
    trunk=trunk.astype(np.float32),

    target=target_normalized.astype(np.float32),


    split=split,
    base_id=base_id,
    n_anom=n_anom,


    branch_mean=branch_mean.astype(np.float32),
    branch_std=branch_std.astype(np.float32),

    sigma_min=np.float32(sigma_min),
    sigma_max=np.float32(sigma_max)
)

print("Dataset saved successfully!")

check = np.load("deeponet_dataset.npz")

for key in check.files:
    print(key, check[key].shape)