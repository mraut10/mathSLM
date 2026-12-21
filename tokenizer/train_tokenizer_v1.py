from tokenizer import Tokenizer

tokenizer = Tokenizer()

with open("../data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()
print("Training tokenizer...", flush=True)
tokenizer.train(text, vocab_size=5000)
tokenizer.save("tokenizer.pkl")

print(len(tokenizer.vocab))