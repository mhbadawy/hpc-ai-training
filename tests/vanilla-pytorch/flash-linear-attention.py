"""Minimal train loop for MultiScaleRetention on synthetic data."""

import torch
import torch.nn as nn
from fla.layers import MultiScaleRetention
from torch.utils.data import DataLoader, Dataset


class SyntheticSequenceDataset(Dataset):
    """Random (seq_len, hidden_size) sequences with a fixed linear target."""

    def __init__(self, num_samples: int, seq_len: int, hidden_size: int, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        self.inputs = torch.randn(num_samples, seq_len, hidden_size, generator=gen)
        # Dummy label: smooth the sequence along time (cheap, deterministic target).
        self.targets = self.inputs.roll(shifts=1, dims=1)

    def __len__(self) -> int:
        return self.inputs.size(0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[idx], self.targets[idx]


class ToyRetentionBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.retention = MultiScaleRetention(
            hidden_size=hidden_size, num_heads=num_heads
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, *_ = self.retention(self.norm(x))
        return y + x


def train(
    *,
    batch_size: int = 16,
    num_heads: int = 2,
    seq_len: int = 1024,
    hidden_size: int = 512,
    num_steps: int = 50,
    lr: float = 1e-3,
    device: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ToyRetentionBlock(hidden_size=hidden_size, num_heads=num_heads).to(
        device=device, dtype=dtype
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    dataset = SyntheticSequenceDataset(
        num_samples=batch_size * num_steps,
        seq_len=seq_len,
        hidden_size=hidden_size,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    step = 0
    for x, target in loader:
        if step >= num_steps:
            break

        x = x.to(device=device, dtype=dtype)
        target = target.to(device=device, dtype=dtype)

        optimizer.zero_grad(set_to_none=True)
        pred = model(x)
        loss = loss_fn(pred, target)
        loss.backward()
        optimizer.step()

        if step % 10 == 0:
            print(f"step {step:4d}  loss {loss.item():.6f}")
        step += 1

    model.eval()
    with torch.no_grad():
        x = torch.randn(2, seq_len, hidden_size, device=device, dtype=dtype)
        y = model(x)
        print(f"done — output shape {tuple(y.shape)}")


if __name__ == "__main__":
    train()
