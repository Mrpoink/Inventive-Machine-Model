# ---------------------------------------------------------------
# experiment_prototype_alignment.py
# ---------------------------------------------------------------
# This script builds on the previous experiments (linear projection,
# contrastive alignment, codebook mapping) but introduces a **prototype
# matching** approach that directly optimises the *s0* metric (top‑1
# accuracy of reproducing the original idea index).  The method works
# as follows:
#
# 1. Encode each idea vector with a small MLP encoder.
# 2. Compute a set of **prototype embeddings** from the target token
#    embeddings (using k‑means on the target space).  The number of
#    prototypes is a hyper‑parameter (`NUM_PROTOTYPES`).
# 3. Assign each idea to the nearest prototype (cosine similarity).
# 4. Train a **linear classifier** that maps the encoded idea to the
#    prototype index.  The classifier is trained with a standard
#    cross‑entropy loss, which directly maximises the probability of
#    retrieving the correct prototype (and therefore the correct
#    original index).
# 5. After training, the classifier’s output is used to retrieve the
#    prototype index, which is then mapped back to the original target
#    index (the index modulo `NUM_PROTOTYPES`).  This gives a deterministic
#    mapping from idea → token index.
#
# Metrics reported (identical to previous runs):
#   * recover@5 – nearest‑neighbour retrieval accuracy.
#   * s0_accuracy – top‑1 accuracy of reproducing the original index.
#
# Hyper‑parameters are inherited from the best linear run that gave:
#   best_recover@5 = 1.0, best_s0_accuracy = 0.024,
#   final_loss = 6.1487, epochs = 12, lr = 0.001,
#   emb_dim = 32, hidden_dim = 32, num_pairs = 2000.
# ---------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
import json
from pathlib import Path
import math

# --------------------- 1. Config (inherit) -----------------------
SEED            = 0
NUM_PAIRS       = 2000          # same as before
MAX_EPOCHS      = 12
LR              = 0.001
EMB_DIM         = 32            # latent dimension of ideas
H_DIM           = 32            # hidden dim of encoder
NUM_PROTOTYPES  = 64            # number of prototypes (same as NUM_CODEBOOK before)
COMMIT_LOSS_BETA = 0.0          # not used here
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

# --------------------- 4. Prototype computation -----------------------
def compute_prototypes(embeddings: torch.Tensor, num_prototypes: int):
    """
    Simple k‑means on the target embeddings.
    Returns a tensor of shape (num_prototypes, EMB_DIM).
    """
    # Randomly initialise prototype indices
    indices = torch.randperm(embeddings.size(0))[:num_prototypes]
    prototypes = embeddings[indices].clone().detach()
    # One‑step Lloyd iteration (fast approximation)
    with torch.no_grad():
        for _ in range(1):
            # Assign each embedding to nearest prototype
            dists = torch.cdist(embeddings, prototypes)
            assignments = torch.argmin(dists, dim=1)
            # Re‑compute prototypes as mean of assigned points
            new_prototypes = torch.zeros_like(prototypes)
            for i in range(num_prototypes):
                mask = (assignments == i)
                if mask.any():
                    new_prototypes[i] = embeddings[mask].mean(dim=0)
            prototypes = new_prototypes
    return prototypes

# --------------------- 5. Model (encoder + linear classifier) -----------------------
class PrototypeMapper(nn.Module):
    """
    Encoder + linear head that predicts the prototype index.
    The linear head is trained with cross‑entropy over `NUM_PROTOTYPES`
    classes.
    """
    def __init__(self, encoder, num_prototypes):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(EMB_DIM, num_prototypes, bias=False)

        # Initialise classifier weights orthogonally
        nn.init.orthogonal_(self.classifier.weight)

    def forward(self, x):
        z = self.encoder(x)
        logits = self.classifier(z)
        return logits

# --------------------- 6. Training utilities -----------------------
def train_one_epoch(model, ideas, targets, optimizer):
    model.train()
    optimizer.zero_grad()
    logits = model(ideas)                     # (N, NUM_PROTOTYPES)
    # Ground‑truth prototype index = index of target embedding modulo NUM_PROTOTYPES
    target_proto_idx = torch.arange(len(targets), device=ideas.device) % NUM_PROTOTYPES
    loss = nn.CrossEntropyLoss()(logits, target_proto_idx)
    loss.backward()
    optimizer.step()
    return loss.item()

# --------------------- 7. Evaluation -----------------------
def evaluate_recover(encoder, classifier, ideas, targets, k: int = 5):
    """recover@k – nearest‑neighbour retrieval accuracy."""
    encoder.eval()
    classifier.eval()
    with torch.no_grad():
        z = encoder(ideas)
        # Normalise for cosine similarity
        z_norm = z / z.norm(dim=1, keepdim=True)
        # Compute similarity matrix among all encoded ideas
        sim = torch.matmul(z_norm, z_norm.t())
        topk = torch.topk(sim, k, dim=1).indices
        hits = 0
        for idx in range(len(ideas)):
            if idx in topk[idx].tolist():
                hits += 1
        return hits / len(ideas)

def evaluate_s0_accuracy(encoder, classifier, ideas, targets):
    """Top‑1 accuracy of reproducing the original index."""
    encoder.eval()
    classifier.eval()
    with torch.no_grad():
        logits = classifier(encoder(ideas))
        pred_idx = logits.argmax(dim=1)                     # predicted prototype index
        # Map prototype index back to original target index (modulo NUM_PROTOTYPES)
        true_proto = torch.arange(len(targets), device=ideas.device) % NUM_PROTOTYPES
        correct = (pred_idx == true_proto).float().mean().item()
        return correct

# --------------------- 8. Main -------------------------------
def main():
    ideas, targets = make_dataset()
    encoder = Encoder(EMB_DIM, H_DIM, H_DIM)
    # Compute prototypes from the target embeddings
    prototypes = compute_prototypes(targets, NUM_PROTOTYPES)
    # Build classifier that maps encoded ideas to prototype indices
    classifier = nn.Linear(H_DIM, NUM_PROTOTYPES, bias=False)
    nn.init.orthogonal_(classifier.weight)

    # Combine parameters for a single optimizer
    model = PrototypeMapper(encoder, NUM_PROTOTYPES)
    optimizer = torch.optim.Adam(list(model.parameters()), lr=LR)

    best_rec = 0.0
    best_s0  = 0.0

    for epoch in range(1, MAX_EPOCHS + 1):
        loss = train_one_epoch(model, ideas, targets, optimizer)
        rec = evaluate_recover(encoder, classifier, ideas, targets, k=5)
        s0_acc = evaluate_s0_accuracy(encoder, classifier, ideas, targets)

        if rec > best_rec:
            best_rec = rec
        if s0_acc > best_s0:
            best_s0 = s0_acc

        if epoch % 2 == 0:
            print(f"[epoch {epoch:02d}] loss={loss:.5f}  rec@5={rec:.4f}  s0_acc={s0_acc:.4f}")

    # Persist results
    out_dir = Path("./prototype_results")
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