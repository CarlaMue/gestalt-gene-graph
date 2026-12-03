"""
Compactness of disease gene modules against a degree-matched null model, and the MDS layouts.

For a module of k genes, every gene gets a pool of the `pool_size` candidates closest to it in log node
strength (module genes excluded). A null set draws one gene from each pool (no gene twice). The statistic is
the mean pairwise distance (-log symmetrised RWR probability) of the module divided by the mean over the
null sets; values below 1 mean that the module is tighter than random genes of similar degree.
"""
import inspect

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS


def make_pools(module, candidates, degree, pool_size, rng):
    log_deg = np.log1p(degree)
    cand = np.array(sorted(set(int(c) for c in candidates) - set(int(m) for m in module)))
    pool_size = min(pool_size, len(cand))
    pools = []
    for g in module:
        key = np.abs(log_deg[cand] - log_deg[g]) + rng.random(len(cand)) * 1e-9     # random tie-breaking
        pools.append(cand[np.argsort(key)[:pool_size]])
    return pools


def sample_null_sets(pools, n_perm, rng):
    k = len(pools)
    out = np.empty((n_perm, k), dtype=np.int64)
    for p in range(n_perm):
        chosen = set()
        for j, pool in enumerate(pools):
            while True:
                c = int(pool[rng.integers(len(pool))])
                if c not in chosen:
                    break
            chosen.add(c)
            out[p, j] = c
    return out


def module_stats(D):
    """Mean and median pairwise distance and mean nearest-neighbour distance; D has shape [..., k, k]."""
    k = D.shape[-1]
    iu = np.triu_indices(k, 1)
    pairs = D[..., iu[0], iu[1]]
    X = D.copy()
    X[..., np.arange(k), np.arange(k)] = np.inf
    return {"mean": pairs.mean(-1), "median": np.median(pairs, -1), "nn": X.min(-1).mean(-1)}


def compare_to_null(observed, null):
    mu, sd = float(null.mean()), float(null.std(ddof=1))
    return dict(observed=float(observed), null_mean=mu, null_sd=sd, z=(float(observed) - mu) / sd,
                ratio_obs_over_null=float(observed) / mu,
                p_emp=(1 + int(np.sum(null <= observed))) / (1 + len(null)))      # one-sided, small = compact


# --------------------------------------------------------------------------------------- MDS
def run_mds(D, seed):
    """Metric MDS of a precomputed distance matrix; returns the 2-D layout and Kruskal's stress-1."""
    kw = dict(n_components=2, n_init=4, max_iter=3000, random_state=seed)
    if "metric_mds" in inspect.signature(MDS).parameters:          # scikit-learn >= 1.8
        est = MDS(metric="precomputed", metric_mds=True, init="random", **kw)
    else:
        est = MDS(dissimilarity="precomputed", **kw)
    Y = est.fit_transform(D)
    d, delta = pdist(Y), squareform(D, checks=False)
    return Y, float(np.sqrt(((d - delta) ** 2).sum() / (d ** 2).sum()))


def compactness_2d(Y, k, rng, n_rand=2000):
    """Mean 2-D distance of the first k points relative to random background subsets of the same size."""
    mod, bg = Y[:k], Y[k:]
    m = pdist(mod).mean()
    rand = np.array([pdist(bg[rng.choice(len(bg), k, replace=False)]).mean() for _ in range(n_rand)])
    return float(m), float(m / rand.mean()), float((rand <= m).mean())


def align(Y, ref):
    """Rotate/reflect Y onto ref (Procrustes without scaling)."""
    Yc, Rc = Y - Y.mean(0), ref - ref.mean(0)
    R, _ = orthogonal_procrustes(Yc, Rc)
    return Yc @ R


def pca_rotate(Y, k):
    """Centre, rotate to the principal axes and flip so that the module centroid lies in the upper right."""
    Yc = Y - Y.mean(0)
    _, _, vt = np.linalg.svd(Yc, full_matrices=False)
    Yr = Yc @ vt.T
    return Yr * np.where(Yr[:k].mean(0) < 0, -1.0, 1.0)
