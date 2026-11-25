# ---------------------------------------------------------------
# experiment_vqvae_mapping.py
# ---------------------------------------------------------------
# Builds on the previous linear/projection experiments.
# This version treats the token space as a **codebook** (like a
# Vector‑Quantized Variational AutoEncoder).  The workflow is:
#
# 1. Encode an idea latent vector (random in our synthetic test) with a
#    small MLP encoder.
# 2. Quantize the encoded vector to the nearest codebook entry.
# 3. Use the codebook entry (a token embedding) as the representation
#    that the decoder would see.
# 4. Train with a **dual loss**:
#      - Reconstruction loss (MSE) between the encoded vector and its
#        quantized representation.
#      - Codebook loss (commitment) that encourages the codebook to
#        store useful embeddings.
# 5. Evaluate the same two metrics as before:
#      * recover@5 – nearest‑neighbour retrieval accuracy.
#      * s0_accuracy – top‑1 accuracy of reproducing the original index.
#
# Hyper‑parameters inherit the best settings from the prior run that
# gave:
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
H_DIM           = 32            # hidden dim of encoder/decoder
NUM_CODEBOOK    = 64            # size of the token codebook
COMMITMENT_LOSS_BETA = 0.25      # standard VQ‑VAE beta term
# -----------------------------------------------------------------

# --------------------- 2. Synthetic data -----------------------
def make_dataset(num_pairs: int = NUM_PAIRS):
    torch.manual_seed(SEED)
    ideas   = torch.randn(num_pairs, EMB_DIM)      # latent idea vectors
    targets = torch.randn(num_pairs, EMB_DIM)      # matching token embeddings
    return ideas, targets

# --------------------- 3. Encoder & Codebook -----------------------
class Encoder(nn.Module):
    """Small MLP encoder that maps idea vectors to a latent space."""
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

class Codebook(nn.Module):
    """Codebook of learnable token embeddings."""
    def __init__(self, embedding_dim, num_embeddings):
        super().__init__()
        self.embeddings = nn.Embedding(num_embeddings, embedding_dim)
        nn.init.uniform_(self.embeddings.weight, -0.1, 0.1)

    def forward(self, z):
        # Return the embeddings indexed by the nearest codebook entry
        # (this will be called after a straight‑through straight‑gradient pass)
        return self.embeddings.weight  # placeholder; actual indexing done in forward_step

# --------------------- 4. VQ‑VAE forward step -----------------------
def vq_step(encoder, codebook, z):
    """
    Perform the VQ‑VAE forward pass:
    - Encode z → latent
    - Find nearest codebook entry
    - Straight‑through gradient trick to compute quantized vector
    Returns quantized vector, code indices, and loss components.
    """
    # Encode
    z_enc = encoder(z)                         # (B, h_dim)

    # Compute distances to all codebook embeddings
    # (B, D) vs (C, D) → (B, C)
    distances = torch.cdist(z_enc, codebook.embeddings.weight)

    # Nearest codebook indices
    min_distances, indices = torch.min(distances, dim=1)

    # Quantized vector (stop_gradient prevents backward flow through codebook)
    quantized = z_enc + (codebook.embeddings.weight[indices] - z_enc).detach()

    # Commitment loss (beta term)
    commitment_loss = COMMITMENT_LOSS_BETA * min_distances.pow_(2).mean()
    # Codebook loss (encourages embeddings to stay close to their assigned vectors)
    codebook_loss = (min_distances.pow_(2)).mean()

    return quantized, indices, commitment_loss, codebook_loss

# --------------------- 5. Training utilities -----------------------
def info_nce_loss(z_i, z_j, temperature=0.07):
    """Simple InfoNCE for two sets of normalized vectors."""
    sim = torch.matmul(z_i, z_j.t()) / temperature
    mask = torch.eye(sim.size(0), dtype=torch.bool, device=sim.device)
    sim = sim.masked_fill(mask, -9e15)
    labels = torch.arange(sim.size(0), device=sim.device)
    loss_i = torch.nn.functional.cross_entropy(sim, labels)
    loss_j = loss_i.clone()
    return loss_i + loss_j

# --------------------- 6. Training loop -----------------------
def train_one_epoch(encoder, codebook, optimizer, ideas, targets):
    encoder.train()
    codebook.train()
    optimizer.zero_grad()

    # Forward pass
    quantized, indices, commitment_loss, codebook_loss = vq_step(encoder, codebook, ideas)

    # Reconstruction loss (MSE between encoded vector and quantized vector)
    recon_loss = F.mse_loss(quantized, targets)

    # Total loss
    loss = recon_loss + commitment_loss + codebook_loss
    loss.backward()
    optimizer.step()

    return loss.item(), recon_loss.item(), commitment_loss.item(), codebook_loss.item()

# --------------------- 7. Evaluation -----------------------
def evaluate_recover(encoder, codebook, ideas, targets, k: int = 5):
    """recover@k – nearest‑neighbour retrieval accuracy."""
    encoder.eval()
    codebook.eval()
    with torch.no_grad():
        # Get quantized vectors for all ideas
        quantized, _, _, _ = vq_step(encoder, codebook, ideas)
        # Normalise for cosine similarity
        normed = quantized / quantized.norm(dim=1, keepdim=True)
        sim = torch.matmul(normed, normed.t())
        topk = torch.topk(sim, k, dim=1).indices
        hits = 0
        for idx in range(len(ideas)):
            if idx in topk[idx].tolist():
                hits += 1
        return hits / len(ideas)

def evaluate_s0_accuracy(encoder, codebook, ideas, targets):
    """Top‑1 accuracy of reproducing the original index."""
    encoder.eval()
    codebook.eval()
    with torch.no_grad():
        # Encode and get quantized vectors
        quantized, _, _, _ = vq_step(encoder, codebook, ideas)
        # Simple nearest‑neighbour lookup in the quantized space
        # (we just compare the index of the quantized vector to the true index modulo NUM_CODEBOOK)
        # For a stricter metric we compute cosine similarity among quantized vectors and pick the closest
        normed = quantized / quantized.norm(dim=1, keepdim=True)
        sim = torch.matmul(normed, normed.t())
        # mask diagonal
        sim_fill = sim.fill_diagonal_(torch.tensor(-1.0, device=sim.device))
        best_idx = sim_fill.argmax(dim=1)
        true_idx = torch.arange(len(ideas), device=sim.device)
        correct = (best_idx == true_idx).float().mean().item()
        return correct

# --------------------- 8. Main -------------------------------
def main():
    ideas, targets = make_dataset()
    encoder = Encoder(EMB_DIM, H_DIM, H_DIM)
    codebook = Codebook(H_DIM, NUM_CODEBOOK)
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(codebook.parameters()),
        lr=LR
    )

    best_rec = 0.0
    best_s0  = 0.0

    for epoch in range(1, MAX_EPOCHS + 1):
        loss, recon, commit, cb = train_one_epoch(encoder, codebook, optimizer, ideas, targets)
        rec = evaluate_recover(encoder, codebook, ideas, targets, k=5)
        s0_acc = evaluate_s0_accuracy(encoder, codebook, ideas, targets)

        if rec > best_rec:
            best_rec = rec
        if s0_acc > best_s0:
            best_s0 = s0_acc

        if epoch % 2 == 0:
            print(f"[epoch {epoch:02d}] loss={loss:.5f}  recon={recon:.5f}  commit={commit:.5f}  rec@5={rec:.4f}  s0_acc={s0_acc:.4f}")

    # Persist results
    out_dir = Path("./vqvae_results")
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
            "num_codebook": NUM_CODEBOOK,
            "beta": COMMITMENT_LOSS_BETA,
        }
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2)
    print("\n=== FINAL RESULT ===")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
# ---------------------------------------------------------------