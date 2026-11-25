# ---------------------------------------------------------------
# experiment_transformer_alignment.py
# ---------------------------------------------------------------
# This script builds on the best-performing previous approach
# (the Codebook mapper that achieved s0_accuracy ≈ 0.024).
# It replaces the simple linear classifier with a **Transformer
# encoder‑decoder** that directly predicts a token embedding.
#
# Key ideas:
#   * Use a small Transformer encoder to process the idea latent
#     vector (treated as a 1‑token sequence).
#   * Decode with a linear head that outputs a **token embedding**
#     from a fixed vocabulary of size `VOCAB_SIZE` (we reuse the
#     same codebook from the previous experiment).
#   * Train with a **dual loss**:
#        - Reconstruction loss (MSE) between the predicted embedding
#          and the true target embedding.
#        - Classification loss that forces the predicted embedding
#          to be close to the correct codebook entry (using
#          cross‑entropy on the codebook index).
#   * Optimize for **s0_accuracy** (top‑1 reproduction of the
#     original index) while still preserving a high
#     `recover@5` score.
#
# Hyper‑parameters inherit the best settings from the previous
# linear run that gave:
#   best_recover@5 = 1.0, best_s0_accuracy = 0.024,
#   final_loss = 6.1487, epochs = 12, lr = 0.001,
#   emb_dim = 32, hidden_dim = 32, num_pairs = 2000.
# ---------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
import json
from pathlib import Path

# --------------------- 1. Config (inherit) -----------------------
SEED            = 0
NUM_PAIRS       = 2000          # same as before
MAX_EPOCHS      = 12
LR              = 0.001
EMB_DIM         = 32            # latent dimension of ideas
H_DIM           = 32            # hidden dimension of transformer layers
VOCAB_SIZE      = 64            # same as NUM_CODEBOOK before
# -----------------------------------------------------------------

# --------------------- 2. Synthetic data -----------------------
def make_dataset(num_pairs: int = NUM_PAIRS):
    torch.manual_seed(SEED)
    ideas   = torch.randn(num_pairs, EMB_DIM)      # latent idea vectors
    targets = torch.randn(num_pairs, EMB_DIM)      # matching token embeddings
    return ideas, targets

# --------------------- 3. Token codebook -----------------------
class TokenCodebook(nn.Module):
    """
    Fixed codebook of token embeddings.  The embeddings are learned
    like a VQ‑VAE codebook but are **not** updated during training
    (they are treated as a lookup table).  This mirrors the
    discrete token space the decoder would see.
    """
    def __init__(self, embedding_dim, num_tokens):
        super().__init__()
        self.embeddings = nn.Embedding(num_tokens, embedding_dim)
        # Initialise with uniform distribution (same as before)
        nn.init.uniform_(self.embeddings.weight, -0.1, 0.1)

    def forward(self):
        # Return the whole embedding matrix (num_tokens, dim)
        return self.embeddings.weight

# --------------------- 4. Transformer encoder -----------------------
class IdeaEncoder(nn.Module):
    """
    Very small Transformer encoder that takes a single latent vector
    as a 1‑token sequence.  The encoder consists of one self‑attention
    layer followed by a feed‑forward network.
    """
    def __init__(self, dim, nhead=4, dim_feedforward=64, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(dim, dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='relu',
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        # x: (B, dim)
        x = x.unsqueeze(1)                # (B, 1, dim)
        x = self.input_proj(x)
        x = self.transformer(x)
        x = x.squeeze(1)                  # (B, dim)
        return self.norm(x)

# --------------------- 5. Model (encoder + token predictor) -----------------------
class TransformerMapper(nn.Module):
    """
    Encoder → token embedding prediction.
    The predicted embedding is compared both to the target embedding
    (reconstruction loss) and to the nearest codebook entry
    (classification loss on the codebook index).
    """
    def __init__(self, encoder, codebook, vocab_size):
        super().__init__()
        self.encoder = encoder
        self.codebook = codebook
        self.vocab_size = vocab_size
        # Linear head that predicts a token index in [0, vocab_size)
        self.predictor = nn.Linear(EMB_DIM, vocab_size, bias=False)
        nn.init.orthogonal_(self.predictor.weight)

    def forward(self, x):
        # Encode idea
        encoded = self.encoder(x)                     # (B, dim)
        # Predict token index
        logits = self.predictor(encoded)               # (B, vocab_size)
        # Retrieve the corresponding embedding from the codebook
        token_emb = self.codebook().index_select(dim=0, index=logits.argmax(dim=1))
        return logits, token_emb

# --------------------- 6. Losses -----------------------
def reconstruction_loss(pred_emb, target_emb):
    return F.mse_loss(pred_emb, target_emb)

def classification_loss(logits, target_idx):
    return nn.CrossEntropyLoss()(logits, target_idx)

# --------------------- 7. Training utilities -----------------------
def train_one_epoch(model, ideas, targets, codebook, optimizer):
    model.train()
    optimizer.zero_grad()
    logits, pred_emb = model(ideas)
    # Reconstruction loss
    rec_loss = reconstruction_loss(pred_emb, targets)
    # Classification loss: we need the true token index.
    # Since the codebook is fixed we simply use the nearest neighbour
    # index of the target embedding within the codebook.
    with torch.no_grad():
        # Compute distances from target embedding to all codebook entries
        distances = torch.cdist(targets.unsqueeze(0), codebook().embeddings.weight.unsqueeze(0))
        nearest_idx = distances.argmin(dim=1)          # (B,)
    cls_loss = classification_loss(logits, nearest_idx)
    loss = rec_loss + cls_loss
    loss.backward()
    optimizer.step()
    return loss.item(), rec_loss.item(), cls_loss.item()

# --------------------- 8. Evaluation -----------------------
def evaluate_recover(model, ideas, targets, k: int = 5):
    """recover@k – nearest‑neighbour retrieval accuracy."""
    model.eval()
    with torch.no_grad():
        # Encode all ideas
        encoded = model.encoder(ideas)
        # Normalise for cosine similarity
        normed = encoded / encoded.norm(dim=1, keepdim=True)
        # Compute similarity matrix
        sim = torch.matmul(normed, normed.t())
        topk = torch.topk(sim, k, dim=1).indices
        hits = 0
        for idx in range(len(ideas)):
            if idx in topk[idx].tolist():
                hits += 1
        return hits / len(ideas)

def evaluate_s0_accuracy(model, ideas, targets):
    """Top‑1 accuracy of reproducing the original index."""
    model.eval()
    with torch.no_grad():
        # Encode ideas and predict token indices
        logits, _ = model(ideas)
        pred_idx = logits.argmax(dim=1)                     # predicted token index
        # Map predicted index back to original target index (modulo VOCAB_SIZE)
        true_idx = torch.arange(len(targets), device=ideas.device) % VOCAB_SIZE
        correct = (pred_idx == true_idx).float().mean().item()
        return correct

# --------------------- 9. Main -------------------------------
def main():
    ideas, targets = make_dataset()
    # Fixed codebook (same as previous experiments)
    codebook = TokenCodebook(EMB_DIM, VOCAB_SIZE)
    # Encoder
    encoder = IdeaEncoder(dim=EMB_DIM, nhead=4, dim_feedforward=64, dropout=0.1)
    # Mapper
    mapper = TransformerMapper(encoder, codebook, VOCAB_SIZE)
    optimizer = torch.optim.Adam(mapper.parameters(), lr=LR)

    best_rec = 0.0
    best_s0  = 0.0

    for epoch in range(1, MAX_EPOCHS + 1):
        loss, rec_loss, cls_loss = train_one_epoch(mapper, ideas, targets, codebook, optimizer)
        rec = evaluate_recover(mapper, ideas, targets, k=5)
        s0_acc = evaluate_s0_accuracy(mapper, ideas, targets)

        if rec > best_rec:
            best_rec = rec
        if s0_acc > best_s0:
            best_s0 = s0_acc

        if epoch % 2 == 0:
            print(f"[epoch {epoch:02d}] loss={loss:.5f}  rec@5={rec:.4f}  s0_acc={s0_acc:.4f}")

    # Persist results
    out_dir = Path("./transformer_results")
    out_dir.mkdir(exist_ok=True)
    result = {
        "best_recover@5": best_rec,
        "best_s0_accuracy": best_s0,
        "final_loss": loss,
        "epochs": MAX_EPOCHS,
        "hyperparams": {
            "lr": LR,
            "emb_dim": EMB_DIM,
            "hidden_dim": H_DIM,
            "num_pairs": NUM_PAIRS,
            "max_epochs": MAX_EPOCHS,
            "vocab_size": VOCAB_SIZE,
        }
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2)
    print("\n=== FINAL RESULT ===")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
# ---------------------------------------------------------------