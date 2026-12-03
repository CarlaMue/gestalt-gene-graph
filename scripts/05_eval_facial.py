"""
Disease gene recovery for the five facial phenotypic series and the restart probabilities of the
untrained baselines, which the later evaluation scripts reuse.

Networks: COMBINED_ONLY and EQUAL (restart probability chosen on the phenotype-similarity objective, see
gene_graph/networks.py) and TRAINED = the model that was trained without the genes of the evaluated series.
Protocol: repeated stratified 3-fold cross-validation (gene_graph/protocol.py).

Output in results/eval/: alpha_selection.csv, facial_splits.csv (every split), facial_summary.csv

    python scripts/05_eval_facial.py
"""
import argparse

import numpy as np
import pandas as pd

from gene_graph import config as C
from gene_graph.model import full_precision, rwr_scores
from gene_graph.networks import BASELINES, Networks
from gene_graph.protocol import evaluate_network


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=10)
    args = ap.parse_args()
    full_precision()
    C.EVAL_DIR.mkdir(parents=True, exist_ok=True)

    nets = Networks()
    baselines = {b: nets.baseline(b)[0] for b in BASELINES}
    alphas = nets.select_alphas(baselines)
    alphas.to_csv(C.EVAL_DIR / "alpha_selection.csv", index=False)
    best = alphas[alphas.selected].set_index(["network", "model_id"]).alpha.to_dict()

    universe = np.arange(nets.N)
    split_rows, summary = [], []
    for sid, d in nets.diseases(C.FACIAL_SERIES).items():
        mid = nets.disease_to_model[sid]
        T_tr, _, a_tr = nets.trained(mid)
        compared = {b: (baselines[b], best[(b, mid)]) for b in BASELINES} | {"TRAINED": (T_tr, a_tr)}
        for name, (T, alpha) in compared.items():
            res = evaluate_network(lambda seeds: rwr_scores(T, alpha, seeds), d["idx"], universe,
                                   args.folds, args.repeats)
            split_rows.append(res.assign(series=sid, network=name))
            summary.append({"series": sid, "name": d["name"], "k_genes": len(d["idx"]), "model_id": mid,
                            "network": name, "alpha": alpha, "AUC": res.AUC.mean(), "AUC_sd": res.AUC.std(),
                            "AUPR": res.AUPR.mean(), "AUPR_sd": res.AUPR.std(),
                            "top1pct_recall": res.top1pct_recall.mean()})
        del T_tr
        print(f"{d['name']} ({len(d['idx'])} genes): "
              + ", ".join(f"{s['network']} {s['AUPR']:.4f}" for s in summary[-3:]), flush=True)

    pd.concat(split_rows).to_csv(C.EVAL_DIR / "facial_splits.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(C.EVAL_DIR / "facial_summary.csv", index=False)
    print("\nAUC-PR\n" + summary.pivot(index="name", columns="network", values="AUPR").round(4).to_string())


if __name__ == "__main__":
    main()
