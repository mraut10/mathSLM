import json
from pathlib import Path
from tokenizer import Tokenizer
from tokenizers import Tokenizer as RustTokenizer
from tokenizers import models, trainers, pre_tokenizers, decoders, Regex

ROOT = Path(__file__).resolve().parent.parent

tokenizer = Tokenizer()
rust_tokenizer = RustTokenizer(models.BPE())

rust_tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
    pre_tokenizers.Split(Regex(tokenizer.pattern), behavior="isolated"),
    pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
])

rust_tokenizer.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(vocab_size=4996, min_frequency=2, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)

print("Training BPE using Rust...", flush=True)
rust_tokenizer.train([str(ROOT / "data" / "trainingdata.txt")], trainer)

# Reconstruct the byte-to-Unicode mapping
bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
cs = bs.copy()

n = 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + n)
        n += 1

token_ids = {chr(c): b for b, c in zip(bs, cs)}

# Convert Rust merges to native Python merges
state = json.loads(rust_tokenizer.to_str())
tokenizer.merges = {}

for i, pair in enumerate(state["model"]["merges"]):
    left, right = pair.split(" ") if isinstance(pair, str) else pair
    idx = 256 + i

    assert left + right not in token_ids, "Duplicate merge output requires additional conversion"

    tokenizer.merges[(token_ids[left], token_ids[right])] = idx
    token_ids[left + right] = idx

tokenizer.build_vocab()
tokenizer.register_special_tokens()

# Verify Python and Rust tokenization
samples = [
    "Hello, how are you?",
    "The derivative of x² is 2x.",
    "Solve 123456 + 789.",
    "∫ x² dx = x³/3 + C",
    "I'm learning mathematics.\n\nLinear algebra is beautiful.",
    "  Multiple   spaces\n"
]

rust_to_python = {idx: token_ids[token] for token, idx in rust_tokenizer.get_vocab().items()}

for text in samples:
    python_ids = tokenizer.encode_ordinary(text)
    rust_ids = [rust_to_python[idx] for idx in rust_tokenizer.encode(text).ids]

    assert python_ids == rust_ids, f"Encoding mismatch: {text!r}"
    assert tokenizer.decode(python_ids) == text

tokenizer.save(ROOT / "tokenizer" / "tokenizer.pkl")

print("Compatibility tests passed.")
print("Vocabulary size:", len(tokenizer.vocab))
print("Tokenizer saved successfully.")