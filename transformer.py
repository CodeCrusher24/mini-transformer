"""
Mini Transformer for Next-Word Prediction
==========================================
A from-scratch Transformer (no HuggingFace) trained on a small corpus.
Exposes a Flask REST API consumed by the frontend.

Architecture overview:
  Token Embedding + Positional Encoding
  → N x TransformerBlock (Multi-Head Self-Attention + FFN)
  → Linear head → Softmax → next-token probabilities
"""

import math
import json
import random
import pickle
import os
import re
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ─────────────────────────────────────────────
# 1.  TRAINING CORPUS
# ─────────────────────────────────────────────
CORPUS = """
The transformer model uses self attention to process sequences in parallel.
Self attention allows the model to weigh the importance of different words.
The encoder processes the input sequence and creates context representations.
The decoder generates output tokens one at a time using attention mechanisms.
Positional encoding adds information about the position of each token.
Multi head attention runs several attention operations in parallel.
The feed forward network processes each position independently.
Layer normalization stabilizes training in deep transformer networks.
The query key and value matrices are learned during training.
Attention scores are computed by multiplying queries and keys.
Softmax converts raw attention scores into a probability distribution.
The transformer architecture was introduced in the attention is all you need paper.
BERT uses bidirectional transformers for language understanding tasks.
GPT uses unidirectional transformers for language generation tasks.
Tokenization splits text into smaller units called tokens.
The vocabulary maps tokens to integer indices for the model.
Embeddings convert token indices into dense vector representations.
Residual connections help gradients flow through deep networks.
Dropout regularization prevents overfitting during transformer training.
The scaled dot product attention divides scores by the square root of dimension.
Cross attention allows the decoder to attend to the encoder output.
Transfer learning fine tunes a pretrained transformer on new tasks.
The context window defines the maximum sequence length the model can handle.
Training a transformer requires large amounts of text data and compute.
The loss function measures how well the model predicts the next token.
Gradient descent updates model weights to minimize the training loss.
Batch normalization and layer normalization improve training stability.
The feed forward layer expands and then contracts the representation dimension.
Attention heads capture different types of linguistic relationships.
The transformer replaced recurrent networks for most sequence tasks.
Natural language processing benefits greatly from transformer architectures.
Machine translation was one of the first tasks transformers excelled at.
The number of attention heads and layers are key hyperparameters.
Larger models with more parameters generally achieve better performance.
Temperature scaling controls the randomness of generated text samples.
Beam search finds more likely output sequences than greedy decoding.
The embedding dimension determines the size of token representations.
Pretraining on large corpora gives transformers broad language knowledge.
Fine tuning adapts the pretrained model to specific downstream tasks.
Tokenizers handle unknown words using subword tokenization methods.
"""

# ─────────────────────────────────────────────
# 2.  SIMPLE WORD-LEVEL TOKENIZER
# ─────────────────────────────────────────────
class Tokenizer:
    def __init__(self):
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}

    def build(self, text: str):
        words = re.findall(r'\b[a-z]+\b', text.lower())
        for w in dict.fromkeys(words):          # preserve insertion order / unique
            if w not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[w] = idx
                self.idx2word[idx] = w
        return self

    def encode(self, text: str):
        return [self.word2idx.get(w, 1)
                for w in re.findall(r'\b[a-z]+\b', text.lower())]

    def decode(self, indices):
        return [self.idx2word.get(i, "<UNK>") for i in indices]

    @property
    def vocab_size(self):
        return len(self.word2idx)


# ─────────────────────────────────────────────
# 3.  MODEL COMPONENTS
# ─────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    """Classic sinusoidal positional encoding (Vaswani et al., 2017)."""
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class MultiHeadSelfAttention(nn.Module):
    """Scaled dot-product multi-head attention."""
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, T, _ = x.shape
        # Project & split into heads
        Q = self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn = self.dropout(F.softmax(scores, dim=-1))

        # Concatenate heads
        out = (attn @ V).transpose(1, 2).contiguous().view(B, T, -1)
        return self.W_o(out)


class FeedForward(nn.Module):
    """Position-wise feed-forward network (expand → GELU → contract)."""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block: LayerNorm → Attention → residual,
                                  LayerNorm → FFN → residual."""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff  = FeedForward(d_model, d_ff, dropout)

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.ff(self.ln2(x))
        return x


class MiniTransformer(nn.Module):
    """
    Decoder-only Transformer for next-token prediction.
    Uses a causal (autoregressive) mask so each position only
    attends to itself and earlier positions.
    """
    def __init__(self, vocab_size: int, d_model: int = 64,
                 n_heads: int = 4, n_layers: int = 3,
                 d_ff: int = 256, max_len: int = 64, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pe    = PositionalEncoding(d_model, max_len, dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.ln_f  = nn.LayerNorm(d_model)
        self.head  = nn.Linear(d_model, vocab_size, bias=False)
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _causal_mask(self, T: int, device):
        return torch.tril(torch.ones(T, T, device=device)).unsqueeze(0).unsqueeze(0)

    def forward(self, idx):
        B, T = idx.shape
        x = self.pe(self.embed(idx))
        mask = self._causal_mask(T, idx.device)
        for block in self.blocks:
            x = block(x, mask)
        return self.head(self.ln_f(x))

    @torch.no_grad()
    def predict_next(self, idx: torch.Tensor, temperature: float = 0.8, top_k: int = 10):
        """Return top-k next-token probabilities for the last position."""
        logits = self.forward(idx)[:, -1, :]          # (1, vocab_size)
        logits = logits / max(temperature, 1e-6)
        # Top-k filtering
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float('-inf')
        probs = F.softmax(logits, dim=-1)
        return probs


# ─────────────────────────────────────────────
# 4.  TRAINING
# ─────────────────────────────────────────────
SAVE_PATH = "/app/model_storage/model.pkl"
os.makedirs("/app/model_storage", exist_ok=True)

def build_dataset(tokens: list, seq_len: int):
    X, Y = [], []
    for i in range(len(tokens) - seq_len):
        X.append(tokens[i : i + seq_len])
        Y.append(tokens[i + 1 : i + seq_len + 1])
    return (torch.tensor(X, dtype=torch.long),
            torch.tensor(Y, dtype=torch.long))


def train_model(epochs: int = 300, seq_len: int = 12,
                batch_size: int = 32, lr: float = 3e-3):
    print("Building tokenizer …")
    tok = Tokenizer().build(CORPUS)
    tokens = tok.encode(CORPUS)
    print(f"Vocab size: {tok.vocab_size}  |  Tokens: {len(tokens)}")

    X, Y = build_dataset(tokens, seq_len)
    model = MiniTransformer(tok.vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    model.train()
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        # Mini-batch SGD
        idx = torch.randperm(len(X))
        total_loss = 0.0
        steps = 0
        for start in range(0, len(X), batch_size):
            batch_idx = idx[start:start + batch_size]
            xb, yb = X[batch_idx], Y[batch_idx]
            logits = model(xb)                          # (B, T, V)
            loss = F.cross_entropy(
                logits.view(-1, tok.vocab_size),
                yb.view(-1),
                ignore_index=0
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            steps += 1
        scheduler.step()
        if epoch % 50 == 0 or epoch == 1:
            elapsed = time.time() - t0
            print(f"Epoch {epoch:>4}/{epochs}  loss={total_loss/steps:.4f}  "
                  f"time={elapsed:.1f}s")

    model.eval()
    with open(SAVE_PATH, "wb") as f:
        pickle.dump({"model": model, "tokenizer": tok, "seq_len": seq_len}, f)
    print(f"\nModel saved to {SAVE_PATH}")
    return model, tok, seq_len


def load_or_train():
    if os.path.exists(SAVE_PATH):
        print(f"Loading model from {SAVE_PATH} …")
        with open(SAVE_PATH, "rb") as f:
            data = pickle.load(f)
        return data["model"], data["tokenizer"], data["seq_len"]
    return train_model()


# ─────────────────────────────────────────────
# 5.  FLASK API
# ─────────────────────────────────────────────
app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app)

MODEL, TOKENIZER, SEQ_LEN = load_or_train()


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    POST { "text": "...", "top_k": 5, "temperature": 0.8, "n_words": 1 }
    Returns top-k next-word predictions with probabilities.
    If n_words > 1, also returns a predicted sequence of n_words
    by greedily chaining top-1 predictions autoregressively.
    """
    body = request.get_json(force=True)
    text = body.get("text", "").strip()
    top_k = int(body.get("top_k", 8))
    temperature = float(body.get("temperature", 0.8))
    n_words = max(1, min(int(body.get("n_words", 1)), 20))  # clamp 1–20

    if not text:
        return jsonify({"error": "text is required"}), 400

    tokens = TOKENIZER.encode(text)
    if not tokens:
        return jsonify({"error": "No known words in input"}), 400

    # ── Step 1: top-k distribution for the very next word ──
    window = tokens[-SEQ_LEN:]
    idx = torch.tensor([window], dtype=torch.long)
    probs = MODEL.predict_next(idx, temperature=temperature, top_k=top_k)
    probs_1d = probs[0]

    top_probs, top_indices = torch.topk(probs_1d, min(top_k, probs_1d.size(0)))
    predictions = [
        {"word": TOKENIZER.idx2word.get(int(i), "<UNK>"),
         "probability": float(p)}
        for i, p in zip(top_indices.tolist(), top_probs.tolist())
        if TOKENIZER.idx2word.get(int(i), "<UNK>") not in ("<PAD>", "<UNK>")
    ]

    # ── Step 2: if n_words > 1, greedily predict the full sequence ──
    predicted_sequence = []
    if n_words > 1:
        running_tokens = list(tokens)
        for _ in range(n_words):
            win = running_tokens[-SEQ_LEN:]
            idx_seq = torch.tensor([win], dtype=torch.long)
            p = MODEL.predict_next(idx_seq, temperature=temperature, top_k=top_k)
            next_token = int(torch.argmax(p[0]).item())
            word = TOKENIZER.idx2word.get(next_token, "<UNK>")
            if word in ("<PAD>", "<UNK>"):
                break
            predicted_sequence.append(word)
            running_tokens.append(next_token)

    return jsonify({
        "predictions": predictions,
        "input_tokens": len(window),
        "predicted_sequence": predicted_sequence,   # [] when n_words == 1
        "n_words": n_words,
    })


@app.route("/api/generate", methods=["POST"])
def generate():
    """
    POST { "text": "...", "steps": 8, "temperature": 0.8 }
    Generates a continuation of the given text.
    """
    body = request.get_json(force=True)
    text = body.get("text", "").strip()
    steps = min(int(body.get("steps", 8)), 30)
    temperature = float(body.get("temperature", 0.8))

    if not text:
        return jsonify({"error": "text is required"}), 400

    tokens = TOKENIZER.encode(text)
    if not tokens:
        return jsonify({"error": "No known words in input"}), 400

    generated = []
    for _ in range(steps):
        window = tokens[-SEQ_LEN:]
        idx = torch.tensor([window], dtype=torch.long)
        probs = MODEL.predict_next(idx, temperature=temperature, top_k=10)
        next_token = torch.multinomial(probs, 1).item()
        word = TOKENIZER.idx2word.get(next_token, "<UNK>")
        if word in ("<PAD>", "<UNK>"):
            break
        tokens.append(next_token)
        generated.append(word)

    return jsonify({"generated_words": generated,
                    "full_text": text + " " + " ".join(generated)})


@app.route("/api/vocab", methods=["GET"])
def vocab_info():
    return jsonify({
        "vocab_size": TOKENIZER.vocab_size,
        "sample_words": random.sample(
            [w for w in TOKENIZER.word2idx if w not in ("<PAD>", "<UNK>")], 10
        )
    })


@app.route("/api/status", methods=["GET"])
def status():
    return jsonify({"status": "ready", "model": "MiniTransformer",
                    "vocab_size": TOKENIZER.vocab_size if TOKENIZER else 0})


@app.route("/", methods=["GET"])
def index():
    return send_from_directory('static', 'index.html')


if __name__ == "__main__":
    print("=" * 55)
    print("  Mini Transformer — Next Word Prediction")
    print("=" * 55)
    app.run(host="0.0.0.0", port=5000, debug=False)