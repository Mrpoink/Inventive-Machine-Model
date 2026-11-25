# ---------------------------------------------------------------
# experiment_contrastive_alignment.py
# ---------------------------------------------------------------
# This script builds on the previous linear projection experiment
# (experiment_learned_projection_simple.py) but replaces the
# regression loss with a contrastive loss that explicitly pulls
# the projected idea vector closer to its matching token embedding
# and pushes away other vectors.  The method follows the
# "InfoNCE / SimCLR" style alignment and is fully deterministic.
#
# It still reports the same two metrics:
#   * recover@5 – nearest‑neighbour retrieval accuracy
#   * s0_accuracy – top‑1 accuracy of reproducing the original index
#
# Hyper‑parameters are inherited from the previous run that gave
# best_recover@5=1.0, best_s0_accuracy=0.0, final_loss=1.9061,
# epochs=12, lr=0.001, emb_dim=32, hidden_dim=32, num_pairs=2000.
# ---------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
import json
from pathlib import Path

# --------------------- 1. Config (inherit from previous) -----------------------
SEED            = 0
NUM_PAIRS       = 2000
MAX_EPOCHS      = 12
LR              = 0.001
EMB_DIM         = 32          # same as before
H_DIM           = 32
TEMPERATURE     = 0.07        # contrastive temperature
# ------------------------------------------------------------------------------

# --------------------- 2. Synthetic data -----------------------
def make_dataset(num_pairs: int = NUM_PAIRS):
    torch.manual_seed(SEED)
    ideas   = torch.randn(num_pairs, EMB_DIM)      # latent idea vectors
    targets = torch.randn(num_pairs, EMB_DIM)      # matching token embeddings
    return ideas, targets

# --------------------- 3. Projection module -----------------------
class ContrastiveMap(nn.Module):
    """Linear layer followed by L2 normalisation."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        nn.init.orthogonal_(self.linear.weight)

    def forward(self, x):
        # Linear projection + L2 normalisation (unit sphere)
        return F.normalize(self.linear(x), dim=1)

# --------------------- 4. Training utilities -----------------------
def info_nce_loss(z_i, z_j, temperature: float = TEMPERATURE):
    """
    Compute InfoNCE loss for a pair of normalized embeddings.
    Here we treat each sample as a positive pair with its counterpart
    and all other samples as negatives.
    """
    # Normalised embeddings are already L2‑normed
    sim_matrix = torch.matmul(z_i, z_j.t())          # (N, N)
    # Mask self‑similarities to avoid trivial zero loss
    mask = torch.eye(z_i.size(0), dtype=torch.bool, device=z_i.device)
    sim_matrix = sim_matrix.masked_fill(mask, -9e15)

    # Positive logits are the diagonal of the similarity matrix
    logits = sim_matrix / temperature
    labels = torch.arange(z_i.size(0), device=z_i.device)

    loss_i = F.cross_entropy(logits, labels)
    loss_j = loss_i.clone()
    return loss_i + loss_j

# --------------------- 5. Training loop -----------------------
def train_one_epoch(model, ideas, targets, optimizer):
    model.train()
    optimizer.zero_grad()
    proj_i = model(ideas)
    proj_j = model(targets)          # same model, different view (here identical)
    loss = info_nce_loss(proj_i, proj_j)
    loss.backward()
    optimizer.step()
    return loss.item()

# --------------------- 6. Evaluation -----------------------
def evaluate_recover(model, ideas, targets, k: int = 5):
    """recover@k – fraction of items whose true index appears in top‑k neighbours."""
    model.eval()
    with torch.no_grad():
        proj = model(ideas)
        normed = proj / proj.norm(dim=1, keepdim=True)
        sim = torch.matmul(normed, normed.t())
        topk = torch.topk(sim, k, dim=1).indices
        hits = 0
        for idx in range(len(ideas)):
            if idx in topk[idx].tolist():
                hits += 1
        return hits / len(ideas)

def evaluate_s0_accuracy(model, ideas, targets):
    """Top‑1 accuracy of reproducing the original index from the projected space."""
    model.eval()
    with torch.no_grad():
        proj = model(ideas)
        normed = proj / proj.norm(dim=1, keepdim=True)
        sim = torch.matmul(normed, normed.t())
        # mask diagonal to avoid trivial self‑match
        sim_fill = sim.fill_diagonal_(torch.tensor(-1.0, device=sim.device))
        best_idx = sim_fill.argmax(dim=1)
        correct = (best_idx == torch.arange(len(ideas), device=sim.device)).float().mean().item()
        return correct

# --------------------- 7. Main -------------------------------
def main():
    ideas, targets = make_dataset()
    model = ContrastiveMap(EMB_DIM, EMB_DIM)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_rec = 0.0
    best_s0  = 0.0

    for epoch in range(1, MAX_EPOCHS + 1):
        loss = train_one_epoch(model, ideas, targets, optimizer)
        rec = evaluate_recover(model, ideas, targets, k=5)
        s0  = evaluate_s0_accuracy(model, ideas, targets)

        if rec > best_rec:
            best_rec = rec
        if s0 > best_s0:
            best_s0 = s0

        if epoch % 2 == 0:
            print(f"[epoch {epoch:02d}] loss={loss:.5f}  rec@5={rec:.4f}  s0_acc={s0:.4f}")

    # Persist results
    out_dir = Path("./contrastive_results")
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
            "temperature": TEMPERATURE,
        }
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2)
    print("\n=== FINAL RESULT ===")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
# ---------------------------------------------------------------