"""
Time-split test: genes whose disease association was published after the network data were frozen
(STRING v12.0, August 2023) are ranked by RWR from the genes known for the disorder before that date
(config.NEW_GENE_CASES). Needs results/eval/alpha_selection.csv (05_eval_facial.py).

For every case and network (COMBINED_ONLY, EQUAL, TRAINED = model trained without the GMDB images of the new gene):
  rank           rank of the new gene among all non-seed genes (ties count in its favour)
  p_deg          share of the 100 non-seed genes closest in log node strength that score at least as high
  loo ranks      rank of each seed gene when it is removed from the seeds and ranked from the remaining ones

Output in results/eval/new_genes/: ranks.csv, loo_ranks.csv, top_predictions.csv (top 50 per network)

    python scripts/08_eval_new_genes.py
"""
import argparse

import numpy as np
import pandas as pd

from gene_graph import config as C
from gene_graph.model import full_precision, rwr_scores
from gene_graph.networks import BASELINES, Networks, read_alphas
from gene_graph.null_model import make_pools


def rank_of(scores, gene, exclude):
    mask = np.ones(len(scores), dtype=bool)
    mask[list(exclude)] = False
    return 1 + int((scores[mask] > scores[gene]).sum()), int(mask.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool_size", type=int, default=100)
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    full_precision()
    out = C.EVAL_DIR / "new_genes"
    out.mkdir(parents=True, exist_ok=True)

    nets = Networks()
    best = read_alphas(C.EVAL_DIR / "alpha_selection.csv")
    gmdb = set(nets.gm_idx)
    series_of = {g: s["name"] for s in C.FACIAL_SERIES.values() for g in s["genes"]}

    cases = {}
    for cid, c in C.NEW_GENE_CASES.items():
        seeds = [g for g in c["seeds"] if g in nets.g2c and g != c["query"]]
        if c["query"] not in nets.g2c or len(seeds) < 2:
            print(f"{cid}: query or seeds not in the network - skipped")
            continue
        cases[cid] = dict(c, q=nets.g2c[c["query"]], s=[nets.g2c[g] for g in seeds], seeds=seeds,
                          model_id=nets.disease_to_model[cid])

    networks = {b: nets.baseline(b) for b in BASELINES}
    rank_rows, loo_rows, top_rows = [], [], []
    for ni, name in enumerate(BASELINES + ["TRAINED"]):
        for ci, (cid, c) in enumerate(cases.items()):
            if name == "TRAINED":
                T, degree, alpha = nets.trained(c["model_id"])
            else:
                (T, degree), alpha = networks[name], best[(name, c["model_id"])]
            s, q = c["s"], c["q"]
            sets = [np.array(s)] + [np.array([x for x in s if x != y]) for y in s]
            S = rwr_scores(T, alpha, sets)
            rank, n = rank_of(S[0], q, s)
            loo = np.array([rank_of(row, y, [x for x in s if x != y])[0] for y, row in zip(s, S[1:])], dtype=float)
            rng = np.random.default_rng([args.seed, ci, ni])
            pool = make_pools([q], np.setdiff1d(np.arange(nets.N), s), degree["strength"], args.pool_size, rng)[0]
            p_deg = (1 + int((S[0][pool] >= S[0][q]).sum())) / (1 + len(pool))
            rank_rows.append({"case": cid, "query": c["query"], "k_seeds": len(s), "network": name,
                              "model_id": c["model_id"] if name == "TRAINED" else "-", "alpha": alpha,
                              "rank": rank, "n_candidates": n, "top_pct": 100 * rank / n, "p_deg": p_deg,
                              "loo_median_rank": float(np.median(loo)), "seeds_ranked_lower": int((loo > rank).sum())})
            loo_rows += [{"case": cid, "network": name, "seed": g, "loo_rank": int(r)} for g, r in zip(c["seeds"], loo)]
            scores = S[0].copy()
            scores[s] = -np.inf
            for r, i in enumerate(np.argsort(-scores, kind="stable")[:args.top], 1):
                g = nets.c2g[int(i)]
                top_rows.append({"case": cid, "network": name, "rank": r, "gene": g, "is_query": int(i) == q,
                                 "in_gmdb": int(i) in gmdb, "facial_series": series_of.get(g, "")})
            print(f"{c['query']:>8} {name:<14} rank {rank:>5} / {n} (top {100 * rank / n:.2f} %), p_deg {p_deg:.3f}")

    pd.DataFrame(rank_rows).to_csv(out / "ranks.csv", index=False)
    pd.DataFrame(loo_rows).to_csv(out / "loo_ranks.csv", index=False)
    pd.DataFrame(top_rows).to_csv(out / "top_predictions.csv", index=False)


if __name__ == "__main__":
    main()
