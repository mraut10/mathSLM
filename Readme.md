# mathSLM

A small language model built from scratch in PyTorch to explore the fundamentals of language modeling, mathematical reasoning, and intelligence.

## Current Status
Pretraining and supervised finetuning has been completed. The model can generate text and act as a chat bot but  does not yet demonstrate reliable
mathematical reasoning or instruction following.

Next steps:
-Reinforcement Learning 


## Features

- Custom byte-pair encoding (BPE) tokenizer
- Decoder-only Transformer architecture
- Multi-head self-attention
- Training and checkpoint management
- finetuning 
- text generation from chat.py

## Project Structure

```text
mathSLM/
├── model/
├── tokenizer/
│   ├── tokenizer.py
│   ├── train_tokenizer.py
│   └── tokenizer.pkl
├── checkpoints/
│   └── best.pt
├── data/
├── train.py
├── chat.py
├── requirements.txt
└── Readme.md
```


## Getting Started

Clone the repository:

```bash
git lfs install
git clone https://github.com/mraut10/mathSLM.git
cd mathSLM
```

Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run inference:

```bash
python3 chat.py
```
## Training Data

Pretraining: 5 GB corpus from FineMath-4+ (2 GB), OpenWebMath (1.2 GB), FineWeb-Edu (0.8 GB), and FineWeb (1 GB).

Total corpus: 1.608B tokens
Training split: 1.579B tokens
Validation split: 29.3M tokens
Tokens processed: ~2.7B
Tokenizer: Custom byte-level BPE, 5,000 vocabulary
Context length: 256 tokens
Hardware: Single NVIDIA RTX 4090 (24 GB)
Throughput: ~40,000 tokens/sec

Supervised Fine-Tuning (SFT): Mathematical problem-solving, reasoning, general knowledge, instruction-following, and everyday conversations. Planned sources include Orca-Math, MetaMathQA, SmolTalk, and OpenHermes 2.5.

SFT configuration: 3 epochs, batch size 32, AdamW optimizer, cosine learning rate decay (2e-5 to 2e-6), and assistant-only cross-entropy loss. Original architecture and tokenizer retained.

An ongoing learning and research project with the primary purpose of understanding reasoning and language modeling. 
