"""
Ranks candidate genes for a set of known disease genes with the released network (RWR from the seed genes).

    python scripts/rank_candidates.py --seeds KMT2D KDM6A --top 30
    python scripts/rank_candidates.py --seeds_file my_genes.txt --model released/final_models/NONE.json --out ranking.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gene_graph import config as C


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="*", default=[], help="gene symbols")
    ap.add_argument("--seeds_file", help="text file with one gene symbol per line")
    ap.add_argument("--model", default=str(C.REPO_ROOT / "released" / "final_models" / "NONE.json"))
    ap.add_argument("--network", default=str(C.NETWORK_TSV), help="used if results/cache/graph.pt does not exist")
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--out", help="write the full ranking to this CSV")
    args = ap.parse_args()

    import torch
    from gene_graph.data import load_network
    from gene_graph.model import GeneGraph, load_pt, rwr_scores

    seeds = list(args.seeds)
    if args.seeds_file:
        seeds += [l.strip() for l in open(args.seeds_file) if l.strip()]
    cache = C.CACHE_DIR / "graph.pt"
    graph = load_pt(cache) if cache.exists() else load_network(args.network)
    g2c, c2g = graph["genes_to_code"], graph["code_to_genes"]
    found = [g for g in dict.fromkeys(seeds) if g in g2c]
    missing = [g for g in seeds if g not in g2c]
    if missing:
        print(f"not in the network: {', '.join(missing)}")
    if not found:
        raise SystemExit("none of the seed genes is in the network")

    model = json.load(open(args.model))
    with torch.no_grad():
        T = GeneGraph(graph, model["weights_clipped"], model["restart_prob"])()
        scores = rwr_scores(T, model["restart_prob"], [np.array([g2c[g] for g in found])])[0]
    scores[[g2c[g] for g in found]] = -np.inf
    order = np.argsort(-scores, kind="stable")[:len(scores) - len(found)]
    ranking = pd.DataFrame({"rank": np.arange(1, len(order) + 1), "gene": [c2g[int(i)] for i in order],
                            "rwr_score": scores[order]})
    print(f"seeds: {', '.join(found)}\n" + ranking.head(args.top).to_string(index=False))
    if args.out:
        ranking.to_csv(args.out, index=False)
        print(f"full ranking written to {Path(args.out)}")


if __name__ == "__main__":
    main()
