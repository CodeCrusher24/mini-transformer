# Mini Transformer — Next Word Prediction

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.0.3-000000?style=flat-square&logo=flask&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)
![No HuggingFace](https://img.shields.io/badge/HuggingFace-none-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![From Scratch](https://img.shields.io/badge/built-from%20scratch-brightgreen?style=flat-square)

> A Transformer built **from scratch** as part of my deep learning journey.  
> No HuggingFace, no pretrained weights, no shortcuts.  
> Pure PyTorch + Flask + vanilla HTML/CSS/JS, fully Dockerized.

---

## What This Is

A hands-on implementation of a **decoder-style Transformer** trained on an NLP corpus to perform next-word prediction and autoregressive text generation. Every component — tokenizer, positional encoding, multi-head self-attention, feed-forward network, training loop — is written from scratch using only PyTorch.

A Flask REST API exposes the model, and a polished web UI lets you interact with it in real time: type a phrase, see top-k predictions ranked by probability, adjust temperature, and watch the model generate continuations word by word.

---

## Architecture

```
Input Tokens  (word-level tokenizer)
      ↓
Token Embedding          d_model = 64
      ↓
Positional Encoding      sinusoidal (Vaswani et al., 2017)
      ↓
Transformer Block × 3
  ├─ Pre-LayerNorm
  ├─ Multi-Head Self-Attention   4 heads, causal mask, d_k = 16
  ├─ Residual connection
  ├─ Pre-LayerNorm
  ├─ Feed-Forward Network        d_ff = 256, GELU activation
  └─ Residual connection
      ↓
Final LayerNorm
      ↓
Linear Head              → vocab_size
      ↓
Softmax → next-token probability distribution
```

### Hyperparameters

| Parameter   | Value             |
|-------------|-------------------|
| d_model     | 64                |
| n_heads     | 4                 |
| n_layers    | 3                 |
| d_ff        | 256               |
| seq_len     | 12                |
| dropout     | 0.1               |
| optimizer   | AdamW             |
| scheduler   | CosineAnnealingLR |
| epochs      | 300               |
| batch_size  | 32                |
| lr          | 3e-3              |

---

## Project Structure

```
mini-transformer-from-scratch/
├── transformer.py          # Model, tokenizer, training loop, Flask API
├── requirements.txt        # torch, flask, flask-cors
├── Dockerfile              # Multi-stage build (builder + slim runtime)
├── docker-compose.yml      # One-command setup with persistent model volume
├── README.md
└── static/
    ├── index.html          # UI shell with architecture diagram panel
    ├── style.css           # Dark-themed, JetBrains Mono + Syne fonts
    └── app.js              # Fetch calls, tab switching, slider bindings
```

---

## Running the Project

### Option 1 — Docker (Recommended)

```bash
# Build and start (first run trains the model, ~1 min)
docker compose up --build

# Open the web UI
open http://localhost:5000

# Subsequent runs skip training — model loaded from the Docker volume
docker compose down
```

### Option 2 — Local (no Docker)

```bash
pip install -r requirements.txt
python transformer.py
# Open http://localhost:5000
```

On first run, the model trains for 300 epochs and is saved to `model.pkl`. Subsequent starts load the checkpoint automatically.

---

## API Reference

| Method | Endpoint         | Description                           |
|--------|------------------|---------------------------------------|
| GET    | `/api/status`    | Health check + vocab size             |
| POST   | `/api/predict`   | Top-k next-word predictions           |
| POST   | `/api/generate`  | Autoregressive text continuation      |
| GET    | `/api/vocab`     | Vocab size + random sample of words   |

### POST `/api/predict`

```json
{
  "text": "the transformer model",
  "top_k": 8,
  "temperature": 0.8,
  "n_words": 5
}
```

**Response:**
```json
{
  "predictions": [
    { "word": "uses", "probability": 0.312 },
    { "word": "learns", "probability": 0.201 }
  ],
  "predicted_sequence": ["uses", "self", "attention", "to", "process"],
  "input_tokens": 3,
  "n_words": 5
}
```

### POST `/api/generate`

```json
{
  "text": "attention scores are",
  "steps": 10,
  "temperature": 0.9
}
```

**Response:**
```json
{
  "generated_words": ["computed", "by", "multiplying", "queries", "and", "keys"],
  "full_text": "attention scores are computed by multiplying queries and keys"
}
```

---

## Key Concepts

| Concept | What it does |
|---|---|
| **Self-Attention** | Each token computes Q·Kᵀ/√d_k scores against all others, then takes a weighted sum of V |
| **Causal Mask** | Lower-triangular mask prevents any token from attending to future positions |
| **Positional Encoding** | Sinusoidal signals (sin/cos at varying frequencies) tell the model where each token sits |
| **Multi-Head Attention** | h parallel attention heads, each in a d_model/h subspace, capture diverse relationships |
| **Residual Connections** | x = x + Sublayer(x) — enables gradient flow through deep stacks |
| **Pre-LayerNorm** | Normalize before each sublayer (more stable than post-LN for small models) |
| **Temperature** | Divide logits by T before softmax — T < 1 sharpens distribution, T > 1 flattens it |
| **AdamW** | Adam optimizer with decoupled weight decay to prevent overfitting |
| **CosineAnnealing** | Gradually decays learning rate following a cosine curve over training |

---

## Implementation Notes

- **No HuggingFace / no pretrained weights** — every weight is trained from scratch on the bundled NLP corpus (~40 sentences, ~300 unique tokens).
- **Word-level tokenizer** built manually: maps unique lowercase words to integer indices, handles `<PAD>` and `<UNK>` tokens.
- **Multi-stage Docker build** keeps the runtime image lean by separating the pip install layer from the application layer.
- **Model persistence** via Docker named volume (`model_data`) — the `.pkl` checkpoint survives container restarts.
- **Temperature + top-k sampling** exposed via UI sliders for interactive experimentation.

---

## Requirements

![torch](https://img.shields.io/badge/torch-2.2.2-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![flask](https://img.shields.io/badge/flask-3.0.3-000000?style=flat-square&logo=flask&logoColor=white)
![flask--cors](https://img.shields.io/badge/flask--cors-4.0.1-lightgrey?style=flat-square)

Python 3.11+. No GPU required — CPU-only PyTorch build.
