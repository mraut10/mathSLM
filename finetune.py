import torch
from pathlib import Path
import numpy as np
import time
import math
import torch.nn.functional as F
from tokenizer.tokenizer import Tokenizer
from model.transformer import GPT

torch.set_float32_matmul_precision("high")

# Device
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

# Model hyperparameters
context_length = 256
n_embd = 768
n_head = 12
n_layer = 20
dropout = 0.1

# Training hyperparameters
batch_size = 32
learning_rate = 2e-5
min_lr = 2e-6
epochs = 3

eval_interval = 500
eval_iters = 50
save_interval = 500

ROOT = Path(__file__).resolve().parent

tokenizer = Tokenizer()
tokenizer.load(ROOT / "tokenizer" / "tokenizer.pkl")

vocab_size = len(tokenizer.vocab)

print("Device:", device)
print("Vocabulary size:", vocab_size)

# Load pretokenized SFT datasets
train_data = np.load(ROOT / "data" / "sft" / "train_tokens.npy", mmap_mode="r")
val_data = np.load(ROOT / "data" / "sft" / "val_tokens.npy", mmap_mode="r")

train_masks = np.load(ROOT / "data" / "sft" / "train_masks.npy", mmap_mode="r")
val_masks = np.load(ROOT / "data" / "sft" / "val_masks.npy", mmap_mode="r")

steps_per_epoch = math.ceil(len(train_data) / batch_size)
train_iters = epochs * steps_per_epoch

print("Training examples:", len(train_data))
print("Validation examples:", len(val_data))
print("Training iterations:", train_iters)

def get_batch(split, indices=None):
    data = train_data if split == "train" else val_data
    masks = train_masks if split == "train" else val_masks

    if indices is None:
        indices = np.random.randint(0, len(data), size=batch_size)

    x = torch.from_numpy(data[indices, :-1].astype(np.int64))
    y = torch.from_numpy(data[indices, 1:].astype(np.int64))
    mask = torch.from_numpy(masks[indices, 1:].astype(bool))

    y[~mask] = -100

    return x.to(device), y.to(device)

def get_loss(model, x, y):
    logits, _ = model(x)
    return F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1), ignore_index=-100)

@torch.no_grad()
def estimate_loss(model):
    model.eval()
    out = {}
    splits = ['train', 'val']
    for split in splits:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xeval, yeval = get_batch(split)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss = get_loss(model, xeval, yeval)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# Initialize the pretrained model
model = GPT(vocab_size, n_embd, n_head, context_length, n_layer, dropout).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, fused=(device == "cuda"))

print("Total parameters:", sum(p.numel() for p in model.parameters()))

best_val_loss = float("inf")
start_step = 0

checkpoint_path = ROOT / "checkpoints" / "sft_latest.pt"

if checkpoint_path.exists():
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    start_step = checkpoint["step"]
    best_val_loss = checkpoint["best_val_loss"]

    print(f"Resuming fine-tuning from step {start_step}")

else:
    checkpoint = torch.load(ROOT / "checkpoints" / "best.pt", map_location="cpu")
    model.load_state_dict(checkpoint["model"])

    print("Pretrained model loaded.")

del checkpoint

def save_checkpoint(step, filename):
    checkpoint_dir = ROOT / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "vocab_size": vocab_size,
        "n_embd": n_embd,
        "n_head": n_head,
        "n_layer": n_layer,
        "context_length": context_length,
        "dropout": dropout,
        "step": step,
        "best_val_loss": best_val_loss
    }, checkpoint_dir / filename)

start_time = time.time()

for i in range(start_step, train_iters):

    # Shuffle training examples for each epoch
    epoch = i // steps_per_epoch
    batch_index = i % steps_per_epoch

    if i == start_step or batch_index == 0:
        permutation = np.random.default_rng(42 + epoch).permutation(len(train_data))

    indices = permutation[batch_index*batch_size:(batch_index+1)*batch_size]

    # Cosine learning rate decay
    progress = i / max(1, train_iters - 1)
    lr = min_lr + 0.5 * (learning_rate - min_lr) * (1 + math.cos(math.pi * progress))

    for group in optimizer.param_groups:
        group["lr"] = lr

    if i % eval_interval == 0:
        losses = estimate_loss(model)

        print(f"Step {i}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        if losses["val"].item() < best_val_loss:
            best_val_loss = losses["val"].item()
            save_checkpoint(i, "sft_best.pt")
            print("Best model saved.")

    x, y = get_batch("train", indices)

    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        loss = get_loss(model, x, y)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()

    if (i + 1) % 100 == 0:
        if device == "cuda":
            torch.cuda.synchronize()

        elapsed = time.time() - start_time
        speed = (i + 1 - start_step) / elapsed
        remaining_hours = (train_iters - i - 1) / speed / 3600

        print(f"Step {i+1}/{train_iters} | Loss: {loss.item():.4f} | LR: {lr:.8f} | Remaining: {remaining_hours:.2f} hours")

    if (i + 1) % save_interval == 0:
        save_checkpoint(i + 1, "sft_latest.pt")

# Final evaluation
losses = estimate_loss(model)

if losses["val"].item() < best_val_loss:
    best_val_loss = losses["val"].item()
    save_checkpoint(train_iters, "sft_best.pt")

save_checkpoint(train_iters, "sft_latest.pt")

print("Fine-tuning complete.")
print("Best validation loss:", best_val_loss)