# mathSLM

A small language model built from scratch in PyTorch to explore the fundamentals of language modeling, mathematical reasoning, and intelligence.

## Current Status
Pretraining has been completed. The current checkpoint is a base language
model, not an instruction-tuned chatbot. It can generate text and
mathematical expressions but does not yet demonstrate reliable
mathematical reasoning or instruction following.

Next steps:
-Supervised Finetuning
-Reinforcement Learning 


## Features

- Custom byte-pair encoding (BPE) tokenizer
- Decoder-only Transformer architecture
- Multi-head self-attention
- Training and checkpoint management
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

An ongoing learning and research project with the primary purpose of understanding reasoning and language modeling. 