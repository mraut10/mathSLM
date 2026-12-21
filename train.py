import torch
from pathlib import Path
import numpy as np
import time
import math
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
learning_rate = 3e-4
min_lr = 3e-5
decay_start = 128000

target_tokens = 2_700_000_000
train_iters = target_tokens // (batch_size * context_length)

eval_interval = 2000
eval_iters = 50
save_interval = 2000

ROOT = Path(__file__).resolve().parent #this gives the parent directory.

tokenizer = Tokenizer()
tokenizer.load(ROOT / "tokenizer" / "tokenizer.pkl")

vocab_size = len(tokenizer.vocab)

print("Device:", device)
print("Vocabulary size:", vocab_size)

# Load pretokenized datasets
train_data = np.memmap(ROOT / "data" / "train.bin", dtype=np.uint16, mode="r")
val_data = np.memmap(ROOT / "data" / "val.bin", dtype=np.uint16, mode="r")

print("Total tokens:", len(train_data) + len(val_data))
print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))

def get_batch(split):
    data = train_data if split == "train" else val_data
    indices = np.random.randint(0, len(data)-context_length, size=batch_size)
    x = torch.from_numpy(np.stack([data[i:i+context_length] for i in indices]).astype(np.int64))
    y = torch.from_numpy(np.stack([data[i+1:i+context_length+1] for i in indices]).astype(np.int64))
    x, y = x.to(device), y.to(device)
    return x, y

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
                logits, loss = model(xeval, yeval)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

# This is the initialization of out model

model = GPT(vocab_size, n_embd, n_head, context_length, n_layer, dropout).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, fused=(device == "cuda"))

print("Total parameters:", sum(p.numel() for p in model.parameters()))

best_val_loss = float("inf")

start_step = 0
checkpoint_path = ROOT / "checkpoints" / "latest.pt"

if checkpoint_path.exists():
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    start_step = checkpoint["step"]
    best_val_loss = checkpoint["best_val_loss"]

    print(f"Resuming training from step {start_step}")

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

    # Cosine learning rate decay
    progress = min(1.0, max(0.0, (i - decay_start) / (train_iters - decay_start)))
    lr = min_lr + 0.5 * (learning_rate - min_lr) * (1 + math.cos(math.pi * progress))

    for group in optimizer.param_groups:
        group["lr"] = lr

    if i % eval_interval == 0:
        losses = estimate_loss(model)

        print(f"Step {i}: train loss {losses['train']:.4f}, "
              f"val loss {losses['val']:.4f}")

        if losses["val"].item() < best_val_loss:
            best_val_loss = losses["val"].item()
            save_checkpoint(i, "best.pt")
            print("Best model saved.")

    x, y = get_batch("train")

    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        logits, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()

    if (i + 1) % 100 == 0:
        if device == "cuda":
            torch.cuda.synchronize()

        elapsed = time.time() - start_time
        processed = (i + 1 - start_step) * batch_size * context_length
        speed = processed / elapsed
        remaining_hours = (train_iters - i - 1) * batch_size * context_length / speed / 3600

        print(f"Step {i+1}/{train_iters} | Loss: {loss.item():.4f} | LR: {lr:.7f} | Speed: {speed:,.0f} tokens/s | Remaining: {remaining_hours:.2f} hours")

    if (i + 1) % save_interval == 0:
        save_checkpoint(i + 1, "latest.pt")

# Final evaluation
losses = estimate_loss(model)

if losses["val"].item() < best_val_loss:
    best_val_loss = losses["val"].item()
    save_checkpoint(train_iters, "best.pt")

save_checkpoint(train_iters, "latest.pt")

print("Training complete.")
print("Best validation loss:", best_val_loss)