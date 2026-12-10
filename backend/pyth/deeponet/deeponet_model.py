import torch 
import torch.nn as nn

class DeepONet(nn.Module):
    def __init__(self, branch_input=208, trunk_input=2, latent_dim=128, hidden_dim=256):
        super().__init__()

        self.branch_net = nn.Sequential(
            nn.Linear(branch_input, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )
        self.trunk_net = nn.Sequential(
                    nn.Linear(trunk_input, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, latent_dim)
                )
        
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, branch_input, trunk_input):
        branch_output = self.branch_net(branch_input)
        trunk_output = self.trunk_net(trunk_input)

        output = torch.einsum(
            "bi,bni->bn",
            branch_output,
            trunk_output
        )
        return output + self.bias

if __name__ == "__main__":
    from deeponet_data import EITDataset, DataLoader

    dataset = EITDataset("deeponet_dataset.npz", "train")

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True
    )

    branch, trunk, target = next(iter(loader))

    model = DeepONet()

    prediction = model(branch, trunk)

    print("--- DEEPONET TEST ---")

    print("Branch input:", branch.shape)
    print("Trunk input:", trunk.shape)

    print("Prediction:", prediction.shape)
    print("Target:", target.shape)

    print("Parameters:", sum(
        p.numel() for p in model.parameters()
    ))

    print("All predictions finite:", torch.isfinite(prediction).all().item())




