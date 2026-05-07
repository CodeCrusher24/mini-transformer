# Mini Transformer — Next Word Prediction
### Assignment 2

A from-scratch Transformer trained on a small NLP corpus.  
No HuggingFace. Pure PyTorch + Flask + vanilla HTML/CSS/JS.

---

## Project Structure

```
transformer_project/
├── transformer.py          # Model definition, training, Flask API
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
Positional Encoding  (sinusoidal)
     ↓
Transformer Block × 3
  ├─ Pre-LayerNorm
  ├─ Multi-Head Self-Attention  (4 heads, causal mask)
  ├─ Residual connection
  ├─ Pre-LayerNorm
  ├─ Feed-Forward Network  (d_ff = 256, GELU)
  └─ Residual connection
     ↓
Final LayerNorm
     ↓
Linear Head  (→ vocab_size)
     ↓
Softmax → Next-token probabilities
```

---

## Running with Docker (recommended)

```bash
# Build and start
docker compose up --build

# First run trains the model (~1 min). Subsequent runs load model.pkl from the volume.
# Open http://localhost:5000 in your browser.

# Stop
docker compose down
```

---

## Running locally (no Docker)

```bash
pip install -r requirements.txt
python transformer.py
# Open http://localhost:5000
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET  | `/api/status`   | Health check + vocab size |
| POST | `/api/predict`  | Top-k next-word predictions |
| POST | `/api/generate` | Autoregressive text continuation |
| GET  | `/api/vocab`    | Vocab info + sample words |

### POST `/api/predict`
```json
{ "text": "the transformer model", "top_k": 8, "temperature": 0.8 }
```

### POST `/api/generate`
```json
{ "text": "attention scores are", "steps": 10, "temperature": 0.9 }
```

---

## Key Concepts (for demo questions)

| Concept | One-liner |
|---------|-----------|
| Self-Attention | Each token attends to all others via Q·Kᵀ/√d_k, weighted sum of V |
| Causal Mask | Lower-triangular mask prevents attending to future tokens |
| Positional Encoding | Sinusoidal signals injected so the model knows token order |
| Multi-Head Attention | h parallel attention functions on d_model/h subspaces |
| Residual Connections | x = x + Sublayer(x) — helps gradients flow through depth |
| LayerNorm | Normalises across feature dim; stabilises deep network training |
| Temperature | Divide logits by T before softmax: T<1 = sharp, T>1 = random |
| AdamW | Adam + weight decay; prevents overfitting in small models |