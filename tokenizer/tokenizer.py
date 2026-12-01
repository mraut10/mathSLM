import regex
import pickle

class Tokenizer:
    def __init__(self):
        self.merges={}
        self.vocab={}
        self.special_tokens={}
        self.pattern=r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""

    def get_stats(self,ids):
        counts = {}
        for pair in zip(ids, ids[1:]):
            if pair in counts:
                counts[pair]+=1
            else:
                counts[pair]=1
        return counts
    
    def merge(self,ids,pair,idx):
        new_ids=[]
        i=0
        while i<len(ids):
            if i<len(ids)-1 and (ids[i], ids[i+1]) == pair:
                new_ids.append(idx)
                i+=2
            else:
                new_ids.append(ids[i])
                i+=1
        return new_ids

    def train(self, text, vocab_size):
        assert vocab_size >= 256

        chunks = regex.findall(self.pattern, text)
        ids = [list(chunk.encode('utf-8')) for chunk in chunks]

        num_merges = vocab_size - 256
        self.merges = {}
        self.special_tokens = {}

        for i in range(num_merges):
            stats = {}

            for chunk in ids:
                chunk_stats = self.get_stats(chunk)

                for pair in chunk_stats:
                    if pair in stats:
                        stats[pair] += chunk_stats[pair]
                    else:
                        stats[pair] = chunk_stats[pair]

            if not stats:
                break

            pair = max(stats, key=stats.get)
            idx = 256 + i
            ids = [self.merge(chunk, pair, idx) for chunk in ids]
            self.merges[pair] = idx

        self.build_vocab()
        self.register_special_tokens()

    def build_vocab(self):
        self.vocab={}
        for i in range(256):
            self.vocab[i] = bytes([i])
        for (p1,p2),idx in self.merges.items():
            self.vocab[idx]=self.vocab[p1]+self.vocab[p2]

    def decode(self,ids):
        tokens=b''.join(self.vocab[idx] for idx in ids)
        text=tokens.decode('utf-8',errors='replace')
        return text
    
    def encode_chunk(self, ids):
        while len(ids) >= 2:
            stats = self.get_stats(ids)

            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))

            if pair not in self.merges:
                break

            idx = self.merges[pair]

            ids = self.merge(ids, pair, idx)

        return ids
    
    def encode_ordinary(self, text):
        chunks = regex.findall(self.pattern, text)
        ids = []

        for chunk in chunks:
            chunk_bytes = list(chunk.encode("utf-8"))
            chunk_ids = self.encode_chunk(chunk_bytes)
            ids.extend(chunk_ids)

        return ids
    
    def encode(self, text):
        special_pattern = "(" + "|".join(
            regex.escape(token) for token in self.special_tokens
        ) + ")"

        parts = regex.split(special_pattern, text)
        ids = []

        for part in parts:
            if part in self.special_tokens:
                ids.append(self.special_tokens[part])
            else:
                ids.extend(self.encode_ordinary(part))

        return ids
    
    def register_special_tokens(self):
        start_idx = 256 + len(self.merges)

        self.special_tokens = {
            "<|endoftext|>": start_idx,
            "<|user|>": start_idx + 1,
            "<|assistant|>": start_idx + 2,
            "<|system|>": start_idx + 3
        }

        for token, idx in self.special_tokens.items():
            self.vocab[idx] = token.encode("utf-8")

    def save(self, path):
        state = {
            "merges": self.merges,
            "vocab": self.vocab,
            "pattern": self.pattern,
            "special_tokens": self.special_tokens
        }

        with open(path, "wb") as f:
            pickle.dump(state, f)

    def load(self, path):
        with open(path, "rb") as f:
            state = pickle.load(f)

        self.merges = state["merges"]
        self.vocab = state["vocab"]
        self.pattern = state["pattern"]
        self.special_tokens = state["special_tokens"]
    
    

            

    
            

    