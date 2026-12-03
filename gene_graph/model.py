"""
The trainable gene graph and Random Walk with Restart (RWR).

Edge weight      w(e) = max(0, sum_m theta_m * e_m(e))          (theta: one weight per evidence type)
Transition       T = D^-1 A   (row-normalised weighted adjacency)
RWR              Q <- alpha * P + (1 - alpha) * Q T,  P = restart distribution over the seed genes
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def full_precision():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def load_pt(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:                         # torch < 1.13
        return torch.load(path, map_location="cpu")


class GeneGraph(nn.Module):
    """Learnable evidence weights theta and restart probability alpha on a fixed multi-evidence network."""

    def __init__(self, graph, weights, restart_prob):
        super().__init__()
        self.num_nodes = graph["num_nodes"]
        self.edge_features = graph["edge_features"].to(DEVICE)
        src, dst = graph["edge_indices"].to(DEVICE).t()
        self.adj_src, self.adj_dst = torch.cat([src, dst]), torch.cat([dst, src])   # undirected
        self.weights = nn.Parameter(torch.as_tensor(weights, dtype=torch.float32).clone().to(DEVICE))
        self.restart_prob = nn.Parameter(torch.tensor(float(restart_prob), device=DEVICE))

    def adjacency(self):
        w = F.relu(self.edge_features @ self.weights)
        adj = torch.zeros(self.num_nodes, self.num_nodes, device=DEVICE)
        adj.index_put_((self.adj_src, self.adj_dst), torch.cat([w, w]), accumulate=True)
        return adj

    @staticmethod
    def transition(adj):
        return (adj / (adj.sum(dim=1, keepdim=True) + 1e-8)).to(torch.float32)

    def forward(self):
        return self.transition(self.adjacency())


def rwr_rows(T, alpha, seeds, k_ref, max_iter=C.MAX_RWR_ITER, tol=C.RWR_TOL):
    """RWR started from each seed gene separately: tensor [K, N], differentiable in T and alpha.

    Stops when the Frobenius norm of the update drops below tol. The tolerance is scaled with
    sqrt(K / k_ref) so that every row is computed with the same accuracy as in a run over k_ref rows
    (the norm grows with the square root of the number of rows). tol=0 runs exactly max_iter iterations.
    """
    seeds = torch.as_tensor(seeds, device=T.device, dtype=torch.long)
    K, N = seeds.numel(), T.size(0)
    P = torch.zeros(K, N, dtype=T.dtype, device=T.device)
    P[torch.arange(K, device=T.device), seeds] = 1.0
    tol = tol * math.sqrt(K / k_ref)
    Q_prev = Q = P
    for it in range(max_iter):
        Q = alpha * P + (1 - alpha) * (Q_prev @ T)
        if it > 0:
            with torch.no_grad():
                if bool(torch.norm(Q - Q_prev) < tol):
                    break
        Q_prev = Q
    return Q


@torch.no_grad()
def rwr_scores(T, alpha, seed_sets, max_iter=C.MAX_RWR_ITER, tol=C.RWR_TOL, chunk=256):
    """RWR from many seed sets at once (uniform restart over the seeds of a set): numpy [n_sets, N].
    A chunk of sets is iterated until every row has converged (update norm < tol)."""
    N, out = T.size(0), []
    for i in range(0, len(seed_sets), chunk):
        sets = seed_sets[i:i + chunk]
        P = torch.zeros(len(sets), N, dtype=T.dtype, device=T.device)
        for r, s in enumerate(sets):
            P[r, torch.as_tensor(np.asarray(s), device=T.device, dtype=torch.long)] = 1.0 / len(s)
        Q = P
        for it in range(max_iter):
            Q_new = alpha * P + (1 - alpha) * (Q @ T)
            done = it > 0 and bool((Q_new - Q).norm(dim=1).max() < tol)
            Q = Q_new
            if done:
                break
        out.append(Q.cpu().numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------------------- loss
class PearsonLoss:
    """Negative Pearson correlation between RWR proximity and phenotype similarity over all ordered pairs
    of distinct training genes. Everything that depends only on the target is computed once."""

    def __init__(self, target):
        K = target.size(0)
        self.mask = ~torch.eye(K, dtype=torch.bool, device=target.device)
        y = target[self.mask]
        self.yc = y - y.mean()
        self.yn = self.yc.norm()

    def __call__(self, rwr):
        x = rwr[self.mask]
        xc = x - x.mean()
        return -(xc * self.yc).sum() / (xc.norm() * self.yn + 1e-12)


def pearson(rwr, target, threshold=-1.0):
    """Correlation over the off-diagonal pairs whose phenotype similarity is >= threshold."""
    K = rwr.size(0)
    m = ~torch.eye(K, dtype=torch.bool, device=rwr.device) & (target >= threshold)
    return torch.corrcoef(torch.stack([rwr[m], target[m]]))[0, 1]


# --------------------------------------------------------------------------------------- validation metrics
@torch.no_grad()
def validation_metrics(R_val, val_idx, target, pool_mask, threshold=C.GM_SIMILARITY_THRESHOLD):
    """Hits@k and Top-k of the validation genes.

    R_val      [V, N] RWR rows of the validation genes
    target     [N, N] phenotype similarity (zero outside the GMDB genes)
    pool_mask  [N] True for the GMDB genes that may be counted (train + validation + test)

    hits_at_k                  share of validation genes whose phenotypically closest GMDB gene is among their
                               k RWR neighbours (rank among all genes, the gene itself excluded)
    num_top_k_phenotypes_threshold   mean number of GMDB genes with similarity > threshold among the k nearest
                               RWR neighbours
    """
    dev, V = R_val.device, R_val.size(0)
    vi = torch.as_tensor(val_idx, device=dev, dtype=torch.long)
    ar = torch.arange(V, device=dev)
    R = R_val.clone()
    R[ar, vi] = 0.0                                    # a gene is not its own neighbour
    S = target[vi]

    top = torch.topk(R, 50, dim=1).indices
    in_pool = pool_mask[top]
    similar = torch.gather(S, 1, top) > threshold
    n20, n50 = in_pool[:, :20].sum(1), in_pool.sum(1)
    n20t, n50t = (in_pool & similar)[:, :20].sum(1), (in_pool & similar).sum(1)

    S2 = S.clone()
    S2[ar, vi] = 0.0
    sim1, closest = S2.max(dim=1)
    ranks = (1 + (R > R.gather(1, closest[:, None])).sum(1)).cpu().numpy().astype(float)
    above = sim1.cpu().numpy() > threshold
    ra = ranks[above]
    nan = float("nan")
    return {
        "hits_at_1": float(np.mean(ranks <= 1)), "hits_at_20": float(np.mean(ranks <= 20)),
        "hits_at_50": float(np.mean(ranks <= 50)),
        "mean_rank": float(np.mean(ranks)), "median_rank": float(np.median(ranks)),
        "mean_rank_above_threshold": float(np.mean(ra)) if ra.size else nan,
        "median_rank_above_threshold": float(np.median(ra)) if ra.size else nan,
        "num_top_20_phenotypes": float(n20.float().mean()), "num_top_50_phenotypes": float(n50.float().mean()),
        "num_top_20_phenotypes_threshold": float(n20t.float().mean()),
        "num_top_50_phenotypes_threshold": float(n50t.float().mean()),
    }
