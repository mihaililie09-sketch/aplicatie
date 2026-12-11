import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import numpy as np

from deeponet_data import EITDataset
from deeponet_model import DeepONet


def main():
    dataset_path = "deeponet_dataset.npz"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dataset = EITDataset(dataset_path, split="train")
    val_dataset = EITDataset(dataset_path, split="validation")

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
    )

    print(f"Device: {device}", flush=True)
    print(f"Train samples: {len(train_dataset)}", flush=True)
    print(f"Validation samples: {len(val_dataset)}", flush=True)
    print(f"Train batches per epoch: {len(train_loader)}", flush=True)

    branch_sample, trunk_sample, _ = train_dataset[0]
    
    model = DeepONet(
        branch_input=branch_sample.shape[-1],
        trunk_input=trunk_sample.shape[-1],
    ).to(device)

    loss_fn = nn.MSELoss()
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-6)

    best_val_loss = float("inf")
    checkpoint_path = "best_deeponet.pt"
    epochs = 2

    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        for batch_index, (branch, trunk, target) in enumerate(train_loader):
            branch = branch.to(device)
            trunk = trunk.to(device)
            target = target.to(device)

            optimizer.zero_grad(set_to_none=True)
            prediction = model(branch, trunk)
            loss = loss_fn(prediction, target)
            loss.backward()
            optimizer.step()

            if (batch_index + 1) % 100 == 0:
                print(
                    f"Epoch {epoch + 1}: "
                    f"batch {batch_index + 1}/{len(train_loader)}",
                    flush=True,
                )

            batch_size = branch.shape[0]
            train_loss_sum += loss.item() * batch_size
            train_count += batch_size

        model.eval()
        val_loss_sum = 0.0
        val_count = 0

        with torch.no_grad():
            for branch, trunk, target in val_loader:
                branch = branch.to(device)
                trunk = trunk.to(device)
                target = target.to(device)

                prediction = model(branch, trunk)
                loss = loss_fn(prediction, target)

                batch_size = branch.shape[0]
                val_loss_sum += loss.item() * batch_size
                val_count += batch_size

        train_loss = train_loss_sum / train_count
        val_loss = val_loss_sum / val_count

        print(
            f"Epoch {epoch + 1:03d}/{epochs} | "
            f"train MSE: {train_loss:.6f} | "
            f"validation MSE: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "branch_input": branch_sample.shape[-1],
                    "trunk_input": trunk_sample.shape[-1],
                    "best_val_loss": best_val_loss,
                },
                checkpoint_path,
            )
            print(f"Checkpoint salvat: {checkpoint_path}")


if __name__ == "__main__":
    main()