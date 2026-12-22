import torch
from pathlib import Path
from tokenizer.tokenizer import Tokenizer
from model.transformer import GPT

ROOT = Path(__file__).resolve().parent

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

tokenizer = Tokenizer()
tokenizer.load(ROOT / "tokenizer" / "tokenizer.pkl")

user_id=tokenizer.special_tokens["<|user|>"]
assistant_id=tokenizer.special_tokens["<|assistant|>"]
eos_id=tokenizer.special_tokens["<|endoftext|>"]

checkpoint = torch.load(ROOT / "checkpoints" / "best.pt", map_location=device, weights_only=True)

model = GPT(checkpoint["vocab_size"], checkpoint["n_embd"], checkpoint["n_head"], checkpoint["context_length"], checkpoint["n_layer"], checkpoint["dropout"]).to(device)

model.load_state_dict(checkpoint["model"])

model.eval()

while True:
    prompt=input("You: ")
    if prompt.lower()=='exit':
        break
    if not prompt.strip():
        continue
    ids=[user_id]+tokenizer.encode_ordinary(prompt.strip())+[eos_id,assistant_id]
    x=torch.tensor([ids],dtype=torch.long,device=device)
    output=model.generate(x,eos_id)
    generated_ids=output[0,len(ids):].tolist()
    response=tokenizer.decode(generated_ids)
    print("mathSLM: ", response)
