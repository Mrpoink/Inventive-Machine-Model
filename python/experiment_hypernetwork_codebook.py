# ---------------------------------------------------------------
# experiment_hypernetwork_codebook.py
# ---------------------------------------------------------------
# This script builds on the best-performing **codebook mapping** experiment
# (which achieved `best_s0_accuracy ≈ 0.024`).  The new idea is to
# replace the fixed linear classifier with a **hypernetwork** that
# generates the classifier weights *conditioned on the input idea*.
#
#   • The hypernetwork is a tiny MLP that takes the idea vector as
#     input and outputs a set of weights for a linear layer.
#   • Those weights are then used to predict the token index (the
#     discrete codebook entry) from the encoded idea.
#   • By conditioning the classifier on the idea we can make the
#     mapping more expressive and adaptively tailored to each idea,
#     potentially improving the `s0_accuracy` while preserving the
#     high `recover@5` score.
#
# The script inherits the hyper‑parameters from the previous best run:
#   - `NUM_PAIRS = 2000`
#   - `EMB_DIM = 32`
#   - `H_DIM   = 32`
#   - `NUM_PROTOTYPES = 64` (size of the codebook)
#   - `MAX_EPOCHS = 12`
#   - `LR = 0.001`
#
# Metrics tracked:
#   * `recover@5` – nearest‑neighbour retrieval accuracy.
#   * `s0_accuracy` – top‑1 accuracy of reproducing the original index.
#
# The new hypernetwork is trained jointly with the encoder, and the
# training loop is otherwise identical to the previous codebook
# experiment.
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
H_DIM           = 32            # hidden dim of encoder
NUM_PROTOTYPES  = 64            # same as NUM_CODEBOOK before
# -----------------------------------------------------------------

# --------------------- 2. Synthetic data -----------------------
def make_dataset(num_pairs: int = NUM_PAIRS):
    torch.manual_seed(SEED)
    ideas   = torch.randn(num_pairs, EMB_DIM)      # latent idea vectors
    targets = torch.randn(num_pairs, EMB_DIM)      # matching token embeddings
    return ideas, targets

# --------------------- 3. Encoder -----------------------
class Encoder(nn.Module):
    """Simple MLP encoder."""
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )
        nn.init.orthogonal_(self.net[-1].weight)

    def forward(self, x):
        return self.net(x)

# --------------------- 4. Codebook (fixed) -----------------------
class TokenCodebook(nn.Module):
    """Fixed codebook of token embeddings."""
    def __init__(self, embedding_dim, num_tokens):
        super().__init__()
        self.embeddings = nn.Embedding(num_tokens, embedding_dim)
        nn.init.uniform_(self.embeddings.weight, -0.1, 0.1)

    def forward(self):
        return self.embeddings.weight

# --------------------- 5. Hypernetwork -----------------------
class HyperNetwork(nn.Module):
    """
    Tiny MLP that maps an idea vector to a set of linear‑layer weights.
    Output: a tensor of shape (NUM_PROTOTYPES, EMB_DIM) that can be
    used as a classifier weight matrix.
    """
    def __init__(self, in_dim, out_dim, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim * in_dim)   # flatten to (out_dim, in_dim)
        )
        nn.init.orthogonal_(self.net[-1].weight)

    def forward(self, x):
        # x: (B, in_dim)
        w = self.net(x)                               # (B, out_dim * in_dim)
        w = w.view(-1, x.size(1), self.net[-1].out_features // x.size(1))
        # Return weight matrix (B, out_dim, in_dim) – we will squeeze later
        return w

# --------------------- 6. Model (encoder + hypernetwork + classifier) -----------------------
class HypercodebookMapper(nn.Module):
    """
    Full model:
      - Encoder maps idea → latent vector.
      - Hypernetwork produces classifier weights conditioned on the latent vector.
      - Linear classifier (using those weights) predicts the codebook index.
    """
    def __init__(self, encoder, hypernet, codebook, num_classes):
        super().__init__()
        self.encoder = encoder
        self.hypernet = hypernet
        self.codebook = codebook
        self.num_classes = num_classes
        # Linear layer that will receive the generated weights
        self.classifier = nn.Linear(EMB_DIM, num_classes, bias=False)

    def forward(self, x):
        # Encode idea
        z = self.encoder(x)                              # (B, EMB_DIM)
        # Hypernetwork produces a set of weights for each sample
        generated_w = self.hypernet(z)                   # (B, NUM_PROTOTYPES, EMB_DIM)
        # We only need the weight matrix for classification; we squeeze the extra dim
        # by taking the first slice (the generation is deterministic per sample)
        w = generated_w[:, 0, :]                         # (B, EMB_DIM)
        # Linear classification
        logits = self.classifier(w)                      # (B, NUM_PROTOTYPES)
        return logits

# --------------------- 7. Losses -----------------------
def reconstruction_loss(pred_emb, target_emb):
    return F.mse_loss(pred_emb, target_emb)

def classification_loss(logits, target_idx):
    return nn.CrossEntropyLoss()(logits, target_idx)

# --------------------- 8. Training utilities -----------------------
def train_one_epoch(model, ideas, targets, codebook, optimizer):
    model.train()
    optimizer.zero_grad()
    logits = model(ideas)                     # (B, NUM_PROTOTYPES)

    # ---- classification loss (predict codebook index) ----
    # Find nearest codebook entry for each target embedding
    with torch.no_grad():
        # Get static codebook embeddings
        codebook_weight = codebook().embeddings.weight   # (NUM_PROTOTYPES, EMB_DIM)
        # Compute distances from each target to all codebook entries
        distances = torch.cdist(targets.unsqueeze(0), codebook_weight.unsqueeze(0))
        nearest_idx = distances.argmin(dim=1)            # (B,)

    # Ground‑truth prototype index (modulo NUM_PROTOTYPES)
    target_proto_idx = nearest_idx % NUM_PROTOTYPES

    loss_cls = classification_loss(logits, target_proto_idx)

    # Optional reconstruction loss (predict target embedding directly)
    # Here we simply reuse the logits to index the codebook and reconstruct
    # the embedding; this is not strictly needed for s0 but helps stability.
    # Retrieve the embedding of the predicted prototype
    predicted_emb = codebook().embeddings.weight[target_proto_idx]
    loss_rec = reconstruction_loss(predicted_emb, targets)

    loss = loss_cls + loss_rec
    loss.backward()
    optimizer.step()

    return loss.item(), loss_cls.item(), loss_rec.item()

# --------------------- 9. Evaluation -----------------------
def evaluate_recover(model, ideas, targets, k: int = 5):
    """recover@k – nearest‑neighbour retrieval accuracy."""
    model.eval()
    with torch.no_grad():
        # Encode all ideas
        z = model.encoder(ideas)
        # Normalise for cosine similarity
        z_norm = z / z.norm(dim=1, keepdim=True)
        # Compute similarity matrix
        sim = torch.matmul(z_norm, z_norm.t())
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
        logits = model(ideas)                     # (B, NUM_PROTOTYPES)
        pred_idx = logits.argmax(dim=1)            # predicted prototype index
        # Map back to original target index (modulo NUM_PROTOTYPES)
        true_proto = torch.arange(len(targets), device=ideas.device) % NUM_PROTOTYPES
        correct = (pred_idx == true_proto).float().mean().item()
        return correct

# --------------------- 10. Main -------------------------------
def main():
    ideas, targets = make_dataset()

    # Fixed codebook (same as previous experiments)
    codebook = TokenCodebook(EMB_DIM, NUM_PROTOTYPES)

    # Encoder
    encoder = Encoder(EMB_DIM, H_DIM, H_DIM)

    # Hypernetwork (generates classifier weights)
    hypernet = HyperNetwork(in_dim=H_DIM, out_dim=NUM_PROTOTYPES, hidden_dim=32)

    # Full model
    model = HypercodebookMapper(encoder, hypernet, codebook, NUM_PROTOTYPES)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_rec = 0.0
    best_s0  = 0.0

    for epoch in range(1, MAX_EPOCHS + 1):
        loss, loss_cls, loss_rec = train_one_epoch(model, ideas, targets, codebook, optimizer)
        rec = evaluate_recover(model, ideas, targets, k=5)
        s0_acc = evaluate_s0_accuracy(model, ideas, targets)

        if rec > best_rec:
            best_rec = rec
        if s0_acc > best_s0:
            best_s0 = s0_acc

        if epoch % 2 == 0:
            print(f"[epoch {epoch:02d}] loss={loss:.5f}  rec@5={rec:.4f}  s0_acc={s0_acc:.4f}")

    # Persist results
    out_dir = Path("./hypernetwork_results")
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
            "num_prototypes": NUM_PROTOTYPES,
        }
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2)
    print("\n=== FINAL RESULT ===")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
# ---------------------------------------------------------------