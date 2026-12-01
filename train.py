import torch
from pathlib import Path

from tokenizer.tokenizer import Tokenizer
from model.transformer import GPT

# Device
device = "cuda" if torch.cuda.is_available() else (
    "mps" if torch.backends.mps.is_available() else "cpu"
)

# Model hyperparameters
context_length = 252
n_embd = 32
n_head = 4
n_layer = 6
dropout = 0.1

# Training hyperparameters
batch_size = 4
learning_rate = 1e-3
train_iters = 10000
eval_interval = 500
eval_iters = 500
save_interval = 500


ROOT = Path(__file__).resolve().parent #this gives the parent directory. 

tokenizer = Tokenizer()
tokenizer.load(ROOT / "tokenizer" / "tokenizer.pkl")

vocab_size = len(tokenizer.vocab)

print("Device:", device)
print("Vocabulary size:", vocab_size)


with open(ROOT / "data" / "input.txt", "r", encoding="utf-8") as f:
    text = f.read()

data = torch.tensor(tokenizer.encode_ordinary(text), dtype=torch.long)

n = int(0.9 * len(data))

train_data = data[:n]
val_data = data[n:]

print("Total tokens:", len(data))
print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))

def get_batch(split):
    data=train_data if split=='train' else val_data
    indices=torch.randint(len(data)-context_length,(batch_size,))  # this gives something of form  tensor([169293, 341113, 509779, 853154])
    x=torch.stack([data[i:i+context_length] for i in indices])
    y=torch.stack([data[i+1:i+context_length+1] for i in indices])
    x,y=x.to(device),y.to(device)
    return x,y

@torch.no_grad()
def estimate_loss(model):
    model.eval()
    out={}
    splits=['train','val']
    for split in splits:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xeval,yeval=get_batch(split)
            logits,loss=model(xeval,yeval)
            losses[k]=loss.item()
        out[split]=losses.mean()
    model.train()
    return out

print("Vocabulary size:", vocab_size)
print("Total tokens:", len(data))
print(data[:30])

# This is the initialization of out model

model=GPT(vocab_size,n_embd,n_head,context_length,n_layer,dropout).to(device)
optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate)

print("Total parameters:", sum(p.numel() for p in model.parameters()))

best_val_loss = float("inf")
save_interval = 5000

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


for i in range(start_step, train_iters):

    if i % eval_interval == 0:
        losses = estimate_loss(model)

        print(f"Step {i}: train loss {losses['train']:.4f}, "
              f"val loss {losses['val']:.4f}")

        if losses["val"].item() < best_val_loss:
            best_val_loss = losses["val"].item()
            save_checkpoint(i, "best.pt")
            print("Best model saved.")

    x, y = get_batch("train")

    logits, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()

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