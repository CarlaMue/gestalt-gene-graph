"""
The networks that are compared in the evaluation, built from the cache written by 02_prepare.py.

COMBINED_ONLY   STRING combined score as edge weight (original confidence scale)
EQUAL           all 18 evidence types with weight 1
TRAINED         learned weights of a model (fold mean at the selected epoch, negative values set to 0)
                and its learned restart probability

The untrained baselines have no learned restart probability. It is chosen from config.ALPHA_GRID on the
training objective only (Pearson correlation between RWR and phenotype similarity on the pooled training
genes), separately for every model so that held-out genes are not used for the choice either.
"""
import json

import numpy as np
import pandas as pd
import torch

from . import config as C
from .model import DEVICE, GeneGraph, load_pt, pearson, rwr_rows

BASELINES = ["COMBINED_ONLY", "EQUAL"]


class Networks:
    def __init__(self, cache_dir=C.CACHE_DIR, models_dir=C.MODELS_DIR):
        self.models_dir = models_dir
        self.graph = load_pt(cache_dir / "graph.pt")
        self.combined = self.graph["combined_score"]
        self.N = self.graph["num_nodes"]
        self.g2c, self.c2g = self.graph["genes_to_code"], self.graph["code_to_genes"]
        self.splits = json.load(open(cache_dir / "splits.json"))
        self.models = json.load(open(cache_dir / "models.json"))["models"]
        self.disease_to_model = json.load(open(cache_dir / "disease_to_model.json"))
        gm = np.load(cache_dir / "gm.npz")
        self.gm_idx, self.gm_sim = gm["gm_idx"].tolist(), gm["gm_sim"]

    @torch.no_grad()
    def _build(self, features, weights, alpha=0.5):
        """Transition matrix plus node degree (number of neighbours) and strength (sum of edge weights)."""
        g = dict(self.graph, edge_features=features)
        model = GeneGraph(g, weights, alpha).eval()
        adj = model.adjacency()
        degree = {"binary": (adj > 0).sum(1).float().cpu().numpy(), "strength": adj.sum(1).cpu().numpy()}
        T = model.transition(adj)
        del adj, model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        return T, degree

    def baseline(self, name):
        if name == "COMBINED_ONLY":
            return self._build(self.combined, torch.ones(1))
        if name == "EQUAL":
            return self._build(self.graph["edge_features"], torch.ones(len(self.graph["weight_names"])))
        raise ValueError(name)

    def final_model(self, model_id):
        path = self.models_dir / f"{model_id}.json"
        if not path.exists():
            raise SystemExit(f"{path} missing - run 04_select_epoch.py (or copy the released models)")
        fm = json.load(open(path))
        if fm["weight_names"] != list(self.graph["weight_names"]):
            raise SystemExit(f"{path}: evidence types differ from the network cache")
        return fm

    def trained(self, model_id, weights=None):
        """Returns (T, degree, alpha). `weights` overrides the stored (clipped) weights."""
        fm = self.final_model(model_id)
        w = torch.tensor(fm["weights_clipped"] if weights is None else weights, dtype=torch.float32)
        T, degree = self._build(self.graph["edge_features"], w, fm["restart_prob"])
        return T, degree, float(fm["restart_prob"])

    @torch.no_grad()
    def select_alphas(self, transitions, grid=C.ALPHA_GRID, max_iter=C.MAX_RWR_ITER, log=print):
        """Restart probability of every untrained network, per model id (see module docstring)."""
        gm_t = torch.tensor(self.gm_idx, device=DEVICE)
        sim = torch.tensor(self.gm_sim, device=DEVICE)
        row = {g: i for i, g in enumerate(self.gm_idx)}
        pooled = {}
        for m in self.models:
            ex = set(m["exclude_idx"])
            pooled[m["model_id"]] = torch.tensor([row[g] for g in self.splits["pooled"] if g not in ex], device=DEVICE)
        rows = []
        for name, T in transitions.items():
            for a in grid:
                R = rwr_rows(T, float(a), self.gm_idx, self.splits["n_pooled"], max_iter=max_iter)[:, gm_t]
                for mid, p in pooled.items():
                    rows.append(dict(network=name, model_id=mid, alpha=float(a),
                                     pooled_corr=pearson(R[p][:, p], sim[p][:, p]).item()))
                del R
                log(f"  alpha selection {name}: alpha = {a}")
        df = pd.DataFrame(rows)
        df["selected"] = False
        df.loc[df.groupby(["network", "model_id"]).pooled_corr.idxmax().values, "selected"] = True
        return df

    def diseases(self, series):
        """{id: {name, idx}} with the genes of every disease that are nodes of the network."""
        out = {}
        for did, d in series.items():
            idx = sorted(self.g2c[g] for g in d["genes"] if g in self.g2c)
            missing = [g for g in d["genes"] if g not in self.g2c]
            if missing:
                print(f"{d['name']}: not in the network: {', '.join(missing)}")
            if len(idx) >= 2:
                out[did] = {"name": d["name"], "idx": idx}
        return out


@torch.no_grad()
def distance_matrix(T, alpha, genes, k_ref, max_iter=C.MAX_RWR_ITER, eps=1e-8):
    """-log of the symmetrised RWR probability between the given genes (sorted node indices)."""
    Q = rwr_rows(T, float(alpha), genes, k_ref, max_iter=max_iter)
    sub = Q[:, torch.tensor(genes, device=Q.device)].double().cpu().numpy()
    D = -np.log((sub + sub.T) / 2 + eps)
    np.fill_diagonal(D, 0.0)
    return D


def read_alphas(path):
    """{(network, model_id): alpha} from an alpha_selection.csv."""
    df = pd.read_csv(path)
    return df[df.selected].set_index(["network", "model_id"]).alpha.to_dict()
