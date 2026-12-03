"""
One-time preparation on the CPU (mostly parsing the network file). Writes results/cache/:

  graph.pt               edge list, normalised evidence scores, STRING combined score, gene index
  gm.npz                 GestaltMatcher similarity between the GMDB genes that are in the network
  splits.json            GMDB genes used for training (pooled train + validation) and held-out test genes
  models.json            the models to train: 'NONE' (all genes) plus one model per facial series and per
                         new-gene case whose genes have GMDB images; those genes are left out of training
  disease_to_model.json  which model evaluates which disease / case ('NONE' if nothing had to be left out)
  series_report.csv      genes per series in the network / in GMDB and their within-series GM similarity

    python scripts/02_prepare.py [--network data/string_and_genemania_network.tsv] [--embeddings data/image_embeddings.csv]
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from gene_graph import config as C
from gene_graph.data import gene_similarity, load_embeddings, load_network, split_genes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", default=str(C.NETWORK_TSV))
    ap.add_argument("--embeddings", default=str(C.EMBEDDINGS_CSV))
    args = ap.parse_args()
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)

    graph = load_network(args.network)
    torch.save(graph, C.CACHE_DIR / "graph.pt")
    g2c, c2g = graph["genes_to_code"], graph["code_to_genes"]
    print(f"network: {graph['num_nodes']:,} genes, {len(graph['edge_indices']):,} edges, "
          f"{len(graph['weight_names'])} evidence types")

    # ---- phenotype similarity and the train/test split of the GMDB genes
    avg = load_embeddings(args.embeddings)
    train, val, test = split_genes(avg)
    pooled = [g2c[g] for g in pd.concat([train, val]).gene_name if g in g2c]     # order matters for the k-fold split
    test = [g2c[g] for g in test.gene_name if g in g2c]
    not_in_network = sorted(set(avg.gene_name) - set(g2c))
    if not_in_network:
        print(f"{len(not_in_network)} GMDB genes are not in the network and are ignored: {', '.join(not_in_network)}")
    gm_idx = sorted(set(pooled) | set(test))
    gm_sim = gene_similarity(avg, [c2g[i] for i in gm_idx])
    np.savez_compressed(C.CACHE_DIR / "gm.npz", gm_idx=np.array(gm_idx), gm_sim=gm_sim)
    json.dump({"pooled": pooled, "test": test, "n_pooled": len(pooled)}, open(C.CACHE_DIR / "splits.json", "w"))
    print(f"GMDB genes in the network: {len(gm_idx)} ({len(pooled)} for training, {len(test)} test)")

    # ---- models: leave the GMDB genes of a disease out of training
    row = {g: i for i, g in enumerate(gm_idx)}
    models = [{"model_id": "NONE", "exclude_idx": [], "exclude_genes": []}]
    disease_to_model, report = {}, []
    all_pairs = gm_sim[np.triu_indices(len(gm_idx), 1)]

    def model_for(case_id, genes):
        ex = sorted(g2c[g] for g in genes if g in g2c and g2c[g] in row)
        if not ex:
            return "NONE", ex
        same = [m["model_id"] for m in models if m["exclude_idx"] == ex]
        if same:
            return same[0], ex
        models.append({"model_id": case_id, "exclude_idx": ex, "exclude_genes": [c2g[i] for i in ex]})
        return case_id, ex

    for sid, s in C.FACIAL_SERIES.items():
        disease_to_model[sid], ex = model_for(sid, s["genes"])
        med = pct = float("nan")
        if len(ex) >= 2:
            p = [row[i] for i in ex]
            sims = gm_sim[np.ix_(p, p)][np.triu_indices(len(p), 1)]
            med, pct = float(np.median(sims)), float((all_pairs < np.median(sims)).mean())
        report.append({"id": sid, "name": s["name"], "n_listed": len(s["genes"]),
                       "n_in_network": sum(g in g2c for g in s["genes"]), "n_in_gmdb": len(ex),
                       "median_gm_similarity": med, "percentile_among_all_pairs": pct})
    # new genes: only the images of the new gene are held out, the seeds were known before the data cutoff
    for cid, c in C.NEW_GENE_CASES.items():
        disease_to_model[cid], ex = model_for(cid, [c["query"]])
        report.append({"id": cid, "name": c["name"], "n_listed": 1, "n_in_network": int(c["query"] in g2c),
                       "n_in_gmdb": len(ex)})

    json.dump({"models": models}, open(C.CACHE_DIR / "models.json", "w"), indent=1)
    json.dump(disease_to_model, open(C.CACHE_DIR / "disease_to_model.json", "w"), indent=1)
    rep = pd.DataFrame(report)
    rep.to_csv(C.CACHE_DIR / "series_report.csv", index=False)
    print("\n" + rep.round(3).to_string(index=False))
    print(f"\n{len(models)} models x {C.NUM_FOLDS} folds to train: {', '.join(m['model_id'] for m in models)}")


if __name__ == "__main__":
    main()
