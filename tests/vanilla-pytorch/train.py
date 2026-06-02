
import math
import os
import sys

try:
    import torch
    import torch.nn as nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, Dataset
    import torch.distributed as dist
    from itertools import cycle, islice
    from tqdm import tqdm

except ImportError:
    sys.exit(2)

torch.manual_seed(1337)


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))

max_epochs = _env_int("MAX_EPOCHS",30)
val_epochs = _env_int("VAL_EPOCHS",5)
batch_size = _env_int("BATCH_SIZE", 32)
block_size = _env_int("BLOCK_SIZE", 64)
max_iters = _env_int("MAX_ITERS", 30000)
eval_interval = _env_int("EVAL_INTERVAL", 100)
learning_rate = _env_float("LR", 1e-2)
eval_iters = _env_int("EVAL_ITERS", 200)
n_embd = _env_int("N_EMBD",64)
n_layer = _env_int("N_LAYER",6)
n_head = _env_int("N_HEAD",16)
dropout = _env_float("DROPOUT",0.2)
device = os.getenv(
    "DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
).lower()
print(f"device used: {device}")
if n_embd % n_head != 0:
    raise ValueError(
        f"N_EMBD ({n_embd}) must be divisible by N_HEAD ({n_head}) for multi-head attention"
    )
print(
    f"model config: n_embd={n_embd} n_layer={n_layer} "
    f"n_head={n_head} dropout={dropout} block_size={block_size}"
)
vocab_size = _env_int("VOCAB_SIZE", 65)
data = torch.randint(0,vocab_size,(1115394,), dtype=torch.long)
print(data.shape,data.dtype)
print(f'vocab size = {vocab_size}')
n = int(.9*len(data))
train_data = data[:n]
val_data = data[n:]
print("len train_data = ",len(train_data))
print("len val_data = ",len(val_data))


print("device used: ",device)



n = int(.9*len(data))

train_data = data[:n]
val_data = data[n:]

print("len train_data = ",len(train_data))
print("len val_data = ",len(val_data))

train_data[:block_size+1]

x = train_data[:block_size]
y = train_data[1:block_size+1]

# for t in range(block_size):
#     context = x[:t+1]
#     target = y[t]
#     print(f"when input is {context} the target is: {target}")


def get_batch(split: str, train_tensor, val_tensor):
    data_t = train_tensor if split == "train" else val_tensor
    ix = torch.randint(len(data_t) - block_size, (batch_size,))
    x = torch.stack([data_t[i : i + block_size] for i in ix])
    y = torch.stack([data_t[i + 1 : i + block_size + 1] for i in ix])
    return x, y


class PlaceholderDataset(Dataset):
    """Fixed-length dummy index; LightningModule samples real windows in each step."""

    def __init__(self, length: int):
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        return torch.tensor(idx)


class CausalSelfAttention(nn.Module):
    def __init__(
        self, n_embd: int, n_head: int, block_size: int, dropout: float
    ):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size)).view(
                1, 1, block_size, block_size
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.proj(y))
        return y


class TransformerBlock(nn.Module):
    def __init__(
        self, n_embd: int, n_head: int, block_size: int, dropout: float
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ff = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):
    """Decoder-only Transformer LM sized by N_EMBD, N_LAYER, N_HEAD, DROPOUT."""

    def __init__(
        self,
        vocab_size: int,
        n_embd: int,
        block_size: int,
        n_layer: int,
        n_head: int,
        dropout: float,
    ):
        super().__init__()
        assert n_embd % n_head == 0
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.pos_embedding = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(n_embd, n_head, block_size, dropout)
            for _ in range(n_layer)
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx: torch.Tensor, targets=None):
        B, T = idx.shape
        tok = self.token_embedding(idx)
        pos = self.pos_embedding(
            torch.arange(T, device=idx.device, dtype=torch.long)
        )
        x = self.drop(tok + pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            logits_flat = logits.view(B * T, -1)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_crop = idx if idx.size(1) <= self.block_size else idx[:, -self.block_size :]
            logits, _ = self(idx_crop)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


@torch.no_grad()
def estimate_loss(model, train_loader, val_loader):
    dev = next(model.parameters()).device
    out = {}
    model.eval()
    loaders = [
        ("train", islice(train_loader, len(val_loader))),
        ("val", val_loader),
    ]
    for split, loader in loaders:
        losses = []
        for _ in loader:
            xb, yb = get_batch(split, train_data, val_data)
            xb, yb = xb.to(dev), yb.to(dev)
            _, loss = model(xb, yb)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out
    
# class LitBigram(L.LightningModule):
#     def __init__(
#         self,
#         train_data: torch.Tensor,
#         val_data: torch.Tensor,
#         vocab_size: int,
#         n_embd: int,
#         block_size: int,
#         n_layer: int,
#         n_head: int,
#         dropout: float,
#         batch_size: int,
#         learning_rate: float,
#         eval_iters: int,
#     ):
#         super().__init__()
#         self.save_hyperparameters(ignore=["train_data", "val_data"])
#         # Keep corpus on CPU; move only batches to accelerator (matches prior manual loop).
#         self._train_data = train_data
#         self._val_data = val_data
#         self.model = GPTLanguageModel(
#             vocab_size=vocab_size,
#             n_embd=n_embd,
#             block_size=block_size,
#             n_layer=n_layer,
#             n_head=n_head,
#             dropout=dropout,
#         )

#     def forward(self, idx, targets=None):
#         return self.model(idx, targets)

#     def training_step(self, batch, batch_idx):
#         x, y = get_batch("train", self._train_data, self._val_data)
#         x, y = x.to(self.device), y.to(self.device)
#         _, loss = self(x, y)
#         self.log("train_loss", loss, prog_bar=True)
#         return loss

#     def validation_step(self, batch, batch_idx):
#         x, y = get_batch("val", self._train_data, self._val_data)
#         x, y = x.to(self.device), y.to(self.device)
#         _, loss = self(x, y)
#         self.log("val_loss", loss, prog_bar=True)
#         return loss

#     def configure_optimizers(self):
#         return torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate)

#     def train_dataloader(self):
#         return DataLoader(PlaceholderDataset(max_iters), batch_size=batch_size, shuffle=False)

#     def val_dataloader(self):
#         return DataLoader(PlaceholderDataset(eval_iters), batch_size=batch_size, shuffle=False)


xb, yb = get_batch("train", train_data, val_data)
print("inputs:")
print(xb.shape)

print("targets:")
print(yb.shape)

# logits, loss = lit_model(xb, yb)
# print(logits.shape)
# print(loss)

# trainer = L.Trainer(
#     max_epochs=max_epochs,
#     check_val_every_n_epoch=val_epochs,
#     accelerator=device,
#     devices=1,
#     #limit_train_batches=max_iters,
#     #limit_val_batches=eval_iters,
#     #val_check_interval=eval_interval,
#     enable_checkpointing=False,
#     logger=False,
# )
# try:
#     trainer.fit(lit_model)
    
# except MisconfigurationException as e:
#     print(e)
#     sys.exit(1)


device_t = torch.device(device)
model = GPTLanguageModel(
    vocab_size, n_embd, block_size, n_layer, n_head, dropout
).to(device_t)
m = model

xb, yb = get_batch("train", train_data, val_data)
xb, yb = xb.to(device_t), yb.to(device_t)
logits, loss = m(xb, yb)
print(logits.shape)
print(loss)

optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)
train_dl = DataLoader(
    PlaceholderDataset(max_iters), batch_size=batch_size, shuffle=False
)
val_dl = DataLoader(
    PlaceholderDataset(eval_iters), batch_size=batch_size, shuffle=False
)
for step, _ in enumerate(
    tqdm(islice(cycle(train_dl), max_iters), total=max_iters, desc="train")
):
    if step % eval_interval == 0:
        losses = estimate_loss(m, train_dl, val_dl)
        print(
            f"step {step}: train loss {losses['train']:.4f}, "
            f"val loss {losses['val']:.4f}"
        )

    xb, yb = get_batch("train", train_data, val_data)
    xb, yb = xb.to(device_t), yb.to(device_t)
    _, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
