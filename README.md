# Mini Transformer — Next Word Prediction

A decoder-only Transformer built **from scratch** — no HuggingFace, no shortcuts.  
Pure PyTorch for the model, Flask for the API, vanilla HTML/CSS/JS for the UI.

> 🚀 **Live Demo:** _coming soon_ <!-- replace with your deployment URL -->

---

## Features

- 🔤 **Predict next word** — see top-k candidates with probability bars
- 🔢 **Predict next n words** — slider to chain up to 20 autoregressive predictions
- ✍️ **Generate text** — free-form continuation with temperature control
- 🌡️ **Temperature control** — tune between focused and creative outputs
- ⚡ **Click to build** — click any predicted word to append it and keep predicting

---

## Project Structure

```
genAI assignment/
├── transformer.py          # Model definition, training loop, Flask API
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── README.md
└── static/
    ├── index.html          # Frontend UI
    ├── style.css
    └── app.js
```

---

## Architecture

```
Input Tokens
     ↓
Token Embedding  (d_model = 64)
     ↓
Positional Encoding  (sinusoidal, Vaswani et al. 2017)
     ↓
Transformer Block × 3
  ├─ Pre-LayerNorm
  ├─ Multi-Head Self-Attention  (4 heads, causal mask)
  ├─ Residual connection
  ├─ Pre-LayerNorm
  ├─ Feed-Forward Network  (d_ff = 256, GELU activation)
  └─ Residual connection
     ↓
Final LayerNorm
     ↓
Linear Head  (→ vocab_size logits)
     ↓
Softmax → Next-token probabilities
```

**Hyperparameters**

| Parameter | Value |
|-----------|-------|
| d_model | 64 |
| Attention heads | 4 |
| Transformer layers | 3 |
| Feed-forward dim | 256 |
| Max sequence length | 64 |
| Dropout | 0.1 |
| Optimizer | AdamW |
| Training epochs | 300 |

---

## ⚠️ Important: Model Scope

This model is trained **only on the small NLP/Transformer corpus** defined in `transformer.py`.  
Its vocabulary is ~150 words. It will only predict words it has seen during training — any unknown word is mapped to `<UNK>`. It is not a general-purpose language model.

---

## Running with Docker (recommended)

```bash
# Build and start
docker compose up --build

# First run trains the model (~1 min).
# Subsequent runs load the saved model.pkl from the volume.

# Open in browser
http://localhost:5000

# Stop
docker compose down
```

---

## Running Locally (no Docker)

```bash
pip install -r requirements.txt
python transformer.py

# Open in browser
http://localhost:5000
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET  | `/api/status`   | Health check + vocab size |
| POST | `/api/predict`  | Top-k next-word predictions + optional n-word sequence |
| POST | `/api/generate` | Autoregressive text continuation |
| GET  | `/api/vocab`    | Vocab size + sample words |

### POST `/api/predict`

```json
{
  "text": "the transformer model uses",
  "top_k": 8,
  "temperature": 0.8,
  "n_words": 5
}
```

**Response:**
```json
{
  "predictions": [
    { "word": "self", "probability": 0.42 },
    { "word": "attention", "probability": 0.31 }
  ],
  "predicted_sequence": ["self", "attention", "to", "process", "sequences"],
  "input_tokens": 4,
  "n_words": 5
}
```

> `n_words` is optional (default: `1`). When > 1, the model greedily chains top-1 predictions to return a full sequence. The `predictions` array always shows the top-k distribution for the **first** next word only.

### POST `/api/generate`

```json
{
  "text": "attention scores are computed by",
  "steps": 10,
  "temperature": 0.9
}
```

**Response:**
```json
{
  "generated_words": ["multiplying", "queries", "and", "keys"],
  "full_text": "attention scores are computed by multiplying queries and keys"
}
```

> **Predict vs Generate:** `/predict` is deterministic (argmax for sequence) and shows probabilities. `/generate` samples stochastically (multinomial) for more varied output.

---

## Deployment

### Railway (recommended — easiest)
```bash
npm install -g @railway/cli
railway login
railway init
railway up
```
Uses your `Dockerfile` automatically. Free tier: 500 hrs/month.

### Render
1. Push this repo to GitHub
2. Go to [render.com](https://render.com) → New → Web Service
3. Connect your repo → Runtime: **Docker** → Port: **5000**
4. Deploy

### Hugging Face Spaces
```bash
pip install huggingface_hub
huggingface-cli login
```
Create a new Space with **Docker** SDK and push this repo. Free, permanent URL, great for ML demos.

---

## Key Concepts

| Concept | Explanation |
|---------|-------------|
| Self-Attention | Each token attends to all others via Q·Kᵀ/√d_k, then takes a weighted sum of V |
| Causal Mask | Lower-triangular mask prevents attending to future tokens (autoregressive) |
| Positional Encoding | Sinusoidal signals injected so the model knows token order |
| Multi-Head Attention | h parallel attention functions on d_model/h dimensional subspaces |
| Residual Connections | x = x + Sublayer(x) — lets gradients flow through depth |
| LayerNorm | Normalises across the feature dimension; stabilises deep network training |
| Temperature | Divide logits by T before softmax — T < 1 = sharp, T > 1 = random |
| AdamW | Adam + decoupled weight decay; prevents overfitting in small models |
| n-word prediction | Autoregressive chaining: feed top-1 prediction back as input, repeat n times |

---

## License

MIT
