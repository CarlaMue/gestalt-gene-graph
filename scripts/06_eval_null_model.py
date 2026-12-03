"""
Compactness of the facial series in each network against a degree-matched null model and the
MDS layouts. Needs results/eval/alpha_selection.csv (05_eval_facial.py).

Networks: Trained (model trained without the genes of the series), AllEqual, CombinedScore. Distances are
-log of the symmetrised RWR probability. Two nulls: degree-matched genes from the whole network (pool of the
100 closest in log strength per module gene) and from the GMDB genes only (pool of 30).

Output in results/eval/null/: null_model_results.csv, mds_layout_metrics.csv, mds_layouts/<series>.npz|json

    python scripts/06_eval_null_model.py [--n_perm 10000]
"""
import argparse
import json

import numpy as np
import pandas as pd

from gene_graph import config as C
from gene_graph import null_model as nm
from gene_graph.model import full_precision
from gene_graph.networks import Networks, distance_matrix, read_alphas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_perm", type=int, default=10000)
    ap.add_argument("--pool_size", type=int, default=100)
    ap.add_argument("--gmdb_pool_size", type=int, default=30)
    ap.add_argument("--background", type=int, default=400, help="background genes in the MDS layouts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--background_seed", type=int, default=42)
    args = ap.parse_args()
    full_precision()
    out = C.EVAL_DIR / "null"
    (out / "mds_layouts").mkdir(parents=True, exist_ok=True)

    nets = Networks()
    best = read_alphas(C.EVAL_DIR / "alpha_selection.csv")
    equal, combined = nets.baseline("EQUAL"), nets.baseline("COMBINED_ONLY")
    k_ref = nets.splits["n_pooled"]
    null_rows, mds_rows = [], []

    for di, (sid, d) in enumerate(nets.diseases(C.FACIAL_SERIES).items()):
        module, mid = d["idx"], nets.disease_to_model[sid]
        T_tr, deg_tr, a_tr = nets.trained(mid)
        compared = {"Trained": (T_tr, deg_tr, a_tr),
                    "AllEqual": (*equal, best[("EQUAL", mid)]),
                    "CombinedScore": (*combined, best[("COMBINED_ONLY", mid)])}
        others = np.setdiff1d(np.arange(nets.N), module)
        background = sorted(int(x) for x in np.random.default_rng([args.background_seed, di])
                            .choice(others, args.background, replace=False))
        candidates = {"degree_matched_all": (range(nets.N), args.pool_size),
                      "degree_matched_gmdb": (nets.gm_idx, args.gmdb_pool_size)}
        layouts = {}
        for ni, (name, (T, degree, alpha)) in enumerate(compared.items()):
            rng = np.random.default_rng([args.seed, di, ni])
            null_sets, needed = {}, set(module) | set(background)
            for null, (cand, size) in candidates.items():
                pools = nm.make_pools(module, cand, degree["strength"], max(size, len(module)), rng)
                null_sets[null] = nm.sample_null_sets(pools, args.n_perm, rng)
                needed |= set(null_sets[null].ravel().tolist())
            genes = sorted(needed)
            D = distance_matrix(T, alpha, genes, k_ref)
            pos = np.full(nets.N, -1, dtype=np.int64)
            pos[genes] = np.arange(len(genes))

            p = pos[module]
            observed = nm.module_stats(D[np.ix_(p, p)])
            for null, sets in null_sets.items():
                ps = pos[sets]
                expected = nm.module_stats(D[ps[:, :, None], ps[:, None, :]])
                for stat in ("mean", "median", "nn"):
                    null_rows.append({"series": sid, "name": d["name"], "k_genes": len(module), "network": name,
                                      "null": null, "statistic": stat, "n_perm": args.n_perm,
                                      **nm.compare_to_null(observed[stat], expected[stat])})

            # MDS of module + background, distances in units of the mean background distance
            bp = pos[background]
            scale = D[np.ix_(bp, bp)][np.triu_indices(len(background), 1)].mean()
            pts = pos[list(module) + background]
            Y, stress = nm.run_mds(D[np.ix_(pts, pts)] / scale, seed=0)
            _, ratio, pct = nm.compactness_2d(Y, len(module), np.random.default_rng(0))
            layouts[name] = Y
            mds_rows.append({"series": sid, "name": d["name"], "network": name, "stress1": stress,
                             "compactness_2d": ratio, "percentile": pct})
        del T_tr

        np.savez_compressed(out / "mds_layouts" / f"{sid}.npz", **{f"Y_{n}": Y for n, Y in layouts.items()})
        json.dump({"series": sid, "name": d["name"], "k": len(module), "genes": [nets.c2g[g] for g in module],
                   "metrics": {r["network"]: r for r in mds_rows if r["series"] == sid}},
                  open(out / "mds_layouts" / f"{sid}.json", "w"), indent=1)
        print(f"{d['name']} done", flush=True)

    res = pd.DataFrame(null_rows)
    res.to_csv(out / "null_model_results.csv", index=False)
    pd.DataFrame(mds_rows).to_csv(out / "mds_layout_metrics.csv", index=False)
    mean = res[res.statistic == "mean"]
    print(mean.pivot_table(index="name", columns=["null", "network"], values="ratio_obs_over_null").round(2).to_string())


if __name__ == "__main__":
    main()
