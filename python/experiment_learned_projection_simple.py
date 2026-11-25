# ---------------------------------------------------------------
# experiment_learned_projection_simple.py
# Minimal, fast experiment that learns a deterministic mapping g
# from idea latent space to token embedding space.
# It reports two metrics:
#   * recover@5  – nearest‑neighbour retrieval accuracy (same as original paper)
#   * s0_accuracy – top‑1 accuracy of predicting the original index
#     from the projected space (i.e., can the model reproduce the
#     correct idea id just from its embedding?).
# ---------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
import json
from pathlib import Path

# --------------------- 1. Config -------------------------------
MAX_VOCAB   = 1000          # kept for API compatibility
SEED        = 0
NUM_PAIRS   = 2000          # smaller dataset for quick run
MAX_EPOCHS  = 12
LR          = 1e-3
EMB_DIM     = 32            # smaller dim for speed
H_DIM       = 32
# --------------------- 2. Synthetic data -----------------------
def make_dataset(num_pairs: int = NUM_PAIRS):
    torch.manual_seed(SEED)
    ideas   = torch.randn(num_pairs, EMB_DIM)      # latent idea vectors
    targets = torch.randn(num_pairs, EMB_DIM)      # target token embeddings
    return ideas, targets

# --------------------- 3. Projection module -------------------
class LearnableMap(nn.Module):
    """Linear projection that will become g()."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        nn.init.orthogonal_(self.linear.weight)

    def forward(self, x):
        return self.linear(x)

# --------------------- 4. Training loop -----------------------
def train_one_epoch(model, ideas, targets, optimizer):
    model.train()
    optimizer.zero_grad()
    proj = model(ideas)
    loss = F.mse_loss(proj, targets)
    loss.backward()
    optimizer.step()
    return loss.item()

# --------------------- 5. Evaluation ------------------------
def evaluate_recover(model, ideas, targets, k: int = 5):
    """recover@k – fraction of items whose true index appears in top‑k neighbours."""
    model.eval()
    with torch.no_grad():
        proj = model(ideas)
        # normalise for cosine similarity
        normed = proj / proj.norm(dim=1, keepdim=True)
        sim = torch.matmul(normed, normed.t())
        topk = torch.topk(sim, k, dim=1).indices
        hits = 0
        for idx in range(len(ideas)):
            # topk[idx] is a tensor of k indices; check if idx is among them
            if idx in topk[idx].tolist():
                hits += 1
        return hits / len(ideas)

def evaluate_s0_accuracy(model, ideas, targets):
    """Top‑1 accuracy of reproducing the original index from the projected vectors."""
    model.eval()
    with torch.no_grad():
        proj = model(ideas)                     # (N, D)
        # cosine similarity matrix
        normed = proj / proj.norm(dim=1, keepdim=True)
        sim = torch.matmul(normed, normed.t())
        # nearest neighbour (excluding self) – we just take the argmax over the whole matrix
        # and compare it to the true index
        # For a stricter top‑1 we compare the highest similarity *other* vector.
        # Simpler: just take the argmax over the similarity row for each i and see if it equals i.
        # Since the diagonal is always the highest (self‑similarity = 1), we mask it out.
        sim_fill = sim.fill_diagonal_(torch.tensor(-1.0))
        best_idx = sim_fill.argmax(dim=1)
        correct = (best_idx == torch.arange(len(ideas), device=sim.device)).float().mean().item()
        return correct

# --------------------- 6. Main -------------------------------
def main():
    ideas, targets = make_dataset()
    model = LearnableMap(EMB_DIM, EMB_DIM)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_recover = 0.0
    best_s0 = 0.0

    for epoch in range(1, MAX_EPOCHS + 1):
        loss = train_one_epoch(model, ideas, targets, optimizer)
        rec = evaluate_recover(model, ideas, targets, k=5)
        s0_acc = evaluate_s0_accuracy(model, ideas, targets)

        if rec > best_recover:
            best_recover = rec
        if s0_acc > best_s0:
            best_s0 = s0_acc

        if epoch % 2 == 0:
            print(f"[epoch {epoch:02d}] loss={loss:.5f}  rec@5={rec:.4f}  s0_acc={s0_acc:.4f}")

    # Save results
    out_dir = Path("./simple_proj_results")
    out_dir.mkdir(exist_ok=True)
    result = {
        "best_recover@5": best_recover,
        "best_s0_accuracy": best_s0,
        "final_loss": loss,
        "epochs": MAX_EPOCHS,
        "hyperparams": {
            "lr": LR,
            "emb_dim": EMB_DIM,
            "hidden_dim": H_DIM,
            "num_pairs": NUM_PAIRS,
            "max_epochs": MAX_EPOCHS,
        }
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2)
    print("\n=== FINAL RESULT ===")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
# ---------------------------------------------------------------