"""
Loading the network and the GestaltMatcher phenotype data.

load_network       network TSV -> node index, edge list and normalised evidence matrix
load_embeddings    one 512-d GestaltMatcher encoding per patient image -> mean encoding per gene
split_genes        train / validation / test split of the GMDB genes, stratified by number of images
gene_similarity    cosine similarity between the mean encodings of two genes
"""
import json

import numpy as np
import pandas as pd

from . import config as C


def load_network(path=C.NETWORK_TSV):
    """Returns a dict with
        edge_indices [E, 2], genes_to_code, code_to_genes, num_nodes   nodes numbered alphabetically by symbol
        edge_features [E, 18], weight_names                            evidence types, min-max normalised to [0, 1]
        combined_score [E, 1]                                          STRING combined score on its own scale
                                                                       (edge weight of the 'Only Combined Score' baseline)
    """
    import torch

    df = pd.read_csv(path, sep="\t", dtype={"gene1": str, "gene2": str})
    missing = [c for c in C.EVIDENCE_TYPES + ["combined_score"] if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} lacks the columns {missing}")
    genes = pd.concat([df["gene1"], df["gene2"]]).astype("category").cat.categories
    genes_to_code = dict(zip(genes, range(len(genes))))
    edges = np.stack([df["gene1"].map(genes_to_code).to_numpy(), df["gene2"].map(genes_to_code).to_numpy()], 1)

    feats = torch.tensor(df[C.EVIDENCE_TYPES].to_numpy(), dtype=torch.float32)
    lo, hi = feats.min(dim=0)[0], feats.max(dim=0)[0]
    feats = (feats - lo) / (hi - lo + 1e-8)
    return {"edge_indices": torch.tensor(edges, dtype=torch.int64), "edge_features": feats,
            "weight_names": list(C.EVIDENCE_TYPES),
            "combined_score": torch.tensor(df[["combined_score"]].to_numpy(), dtype=torch.float32),
            "genes_to_code": genes_to_code, "code_to_genes": {v: k for k, v in genes_to_code.items()},
            "num_nodes": len(genes)}


def load_embeddings(path=C.EMBEDDINGS_CSV):
    """CSV with one row per image: gene_name, encoding.
    Returns one row per gene (in order of first appearance): gene_name, avg_encoding (float32), count."""
    parse = lambda s: np.array(json.loads(s)).astype(np.float32)
    df = pd.read_csv(path, converters={"encoding": parse})
    rows = [{"gene_name": g, "avg_encoding": np.mean(np.stack(grp["encoding"].values), axis=0), "count": len(grp)}
            for g, grp in df.groupby("gene_name", sort=False)]
    return pd.DataFrame(rows)


def split_genes(avg, train_ratio=C.TRAIN_RATIO, val_ratio=C.VAL_RATIO, test_ratio=C.TEST_RATIO):
    """Random split of the genes, done separately for genes with <7, 7-19, 20-49 and >=50 images so that
    well and poorly represented genes are spread evenly over the three sets."""
    bins = [avg[avg["count"] < 7], avg[(avg["count"] >= 7) & (avg["count"] < 20)],
            avg[(avg["count"] >= 20) & (avg["count"] < 50)], avg[avg["count"] >= 50]]
    train, val, test = [], [], []
    for sub in bins:
        tr = sub.sample(frac=train_ratio, random_state=C.SPLIT_RANDOM_STATE)
        va = sub.drop(tr.index).sample(frac=val_ratio / (val_ratio + test_ratio), random_state=C.SPLIT_RANDOM_STATE)
        train.append(tr)
        val.append(va)
        test.append(sub.drop(tr.index).drop(va.index))
    return tuple(pd.concat(x, ignore_index=True) for x in (train, val, test))


def gene_similarity(avg, genes):
    """Cosine similarity between the mean encodings of `genes` (diagonal = 1).

    Each pair is computed on its own (normalised vectors, 1 x 512 product), which reproduces
    sklearn.metrics.pairwise.cosine_similarity called pair by pair bit for bit."""
    from sklearn.preprocessing import normalize

    enc = dict(zip(avg["gene_name"], avg["avg_encoding"]))
    X = [normalize(enc[g].reshape(1, -1)) for g in genes]
    n = len(genes)
    S = np.ones((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            S[i, j] = S[j, i] = (X[i] @ X[j].T)[0, 0]
    return S
