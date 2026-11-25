# ---------------------------------------------------------------
# experiment_transformer_alignment_fixed.py
# ---------------------------------------------------------------
# Fixed version of the Transformer alignment experiment.
# The only change is how we access the codebook embeddings:
# we store them once in a variable (`codebook_embeddings`) and
# reuse that tensor for distance calculations.
# All other logic (dual loss, metrics, hyper‑parameters) is the
# same as the previous attempt.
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
    Fixed codebook of token embeddings.
    The embeddings are **not** updated during training – they act as a
    static lookup table that mimics a discrete vocabulary.
    """
    def __init__(self, embedding_dim, num_tokens):
        super().__init__()
        self.embeddings = nn.Embedding(num_tokens, embedding_dim)
        nn.init.uniform_(self.embeddings.weight, -0.1, 0.1)

    def forward(self):
        # Return the embedding matrix (num_tokens, dim)
        return self.embeddings.weight

# --------------------- 4. Transformer encoder -----------------------
class IdeaEncoder(nn.Module):
    """
    Very small Transformer encoder that processes a single latent vector
    as a 1‑token sequence.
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
        # (we take the embedding at the predicted index)
        token_emb = self.codebook().index_select(dim=0, index=logits.argmax(dim=1))
        return logits, token_emb

# --------------------- 6. Losses -----------------------
def reconstruction_loss(pred_emb, target_emb):
    return F.mse_loss(pred_emb, target_emb)

def classification_loss(logits, target_idx):
    return nn.CrossEntropyLoss()(logits, target_idx)

# --------------------- 7. Training utilities -----------------------
def train_one_epoch(model, ideas, targets, codebook, optimizer):
    """
    One training step.
    - `model`   : TransformerMapper
    - `ideas`   : latent idea vectors (B, EMB_DIM)
    - `targets` : matching token embeddings (B, EMB_DIM)
    - `codebook`: TokenCodebook instance (used to map predicted index → embedding)
    - `optimizer`: Adam optimizer for model parameters
    Returns:
        loss (total), reconstruction_loss, classification_loss
    """
    model.train()
    optimizer.zero_grad()
    logits, pred_emb = model(ideas)

    # ----- reconstruction loss (MSE) -----
    rec_loss = reconstruction_loss(pred_emb, targets)

    # ----- classification loss (predict token index) -----
    # We need the *true* token index.  Because the codebook is fixed we can
    # find the nearest codebook entry to the target embedding and use its index.
    with torch.no_grad():
        # Get the static codebook embeddings tensor
        codebook_embeddings = codebook().embeddings.weight  # (VOCAB_SIZE, EMB_DIM)
        # Compute L2 distance from each target to every codebook entry
        distances = torch.cdist(targets.unsqueeze(0), codebook_embeddings.unsqueeze(0))
        nearest_idx = distances.argmin(dim=1)          # (B,)

    cls_loss = classification_loss(logits, nearest_idx)

    # Total loss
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

    # Mapper (Transformer that predicts a token embedding)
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
    out_dir = Path("./transformer_fixed_results")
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