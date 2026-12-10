
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class EITDataset(Dataset):

    def __init__(self, dataset_path, split="train"):

        data = np.load(dataset_path)

        self.branch = torch.from_numpy(
            data["branch"].astype(np.float32)
        )

        self.trunk = torch.from_numpy(
            data["trunk"].astype(np.float32)
        )

        self.target = torch.from_numpy(
            data["target"].astype(np.float32)
        )

        split_values = data["split"]

        split_mapping = {
            "train": 0,
            "validation": 1,
            "test": 2
        }

        if split not in split_mapping:
            raise ValueError(f"Unknown split: {split}")

        self.indices = np.where(
            split_values == split_mapping[split]
        )[0]

        data.close()

        assert self.branch.shape[0] == self.target.shape[0]
        assert self.trunk.shape[0] == self.target.shape[1]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        sample_idx = self.indices[index]

        branch_input = self.branch[sample_idx]
        trunk_input = self.trunk
        target_values = self.target[sample_idx]

        return branch_input, trunk_input, target_values


if __name__ == "__main__":

    dataset_path = "deeponet_dataset.npz"

    train_dataset = EITDataset(dataset_path, "train")
    val_dataset = EITDataset(dataset_path, "validation")
    test_dataset = EITDataset(dataset_path, "test")
    
    branch, trunk, target = train_dataset[0]

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True
    )

    branch_batch, trunk_batch, target_batch = next(iter(train_loader))
