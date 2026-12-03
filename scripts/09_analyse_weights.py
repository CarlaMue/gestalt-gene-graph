"""
How much each evidence type contributes to the edge weights of a model.

For evidence type m with normalised score e_m (0 = absent on the edge) and weight theta_m:
  frac_edges          share of edges with e_m > 0
  e_median, e_q05, e_q95   distribution of e_m on the edges that carry m
  contrib_present     mean of theta_m * e_m over the edges that carry m
  share_of_weight     sum over edges of theta_m * e_m, divided by the same sum over all evidence types
  top_contributor     share of the edges with positive weight on which m contributes most
plus mean / SD / quartiles of theta_m over the 10 folds.

Output in results/eval/weights/: weight_analysis.csv, weight_global.json

    python scripts/09_analyse_weights.py [--model NONE]
"""
import argparse
import json

import numpy as np
import pandas as pd

from gene_graph import config as C


def fold_stats(W):
    q1, med, q3 = np.percentile(W, [25, 50, 75], axis=0)
    return dict(theta_mean=W.mean(0), theta_sd=W.std(0, ddof=1), theta_median=med, theta_q1=q1, theta_q3=q3,
                folds_nonpositive=(W <= 0).sum(0))


def analyse(F, theta, chunk=1_000_000):
    E, M = F.shape
    n_present, contrib, top = np.zeros(M, np.int64), np.zeros(M), np.zeros(M, np.int64)
    n_positive = 0
    for i in range(0, E, chunk):                       # chunks keep the memory use low for 7.4 M edges
        X = F[i:i + chunk].astype(np.float64)
        n_present += (X > 0).sum(0)
        Cm = X * theta
        contrib += Cm.sum(0)
        positive = Cm.sum(1) > 0
        n_positive += int(positive.sum())
        if positive.any():
            top += np.bincount(Cm[positive].argmax(1), minlength=M)
    rows = []
    for m in range(M):
        e = F[:, m][F[:, m] > 0].astype(np.float64)
        q05, q50, q95 = np.percentile(e, [5, 50, 95]) if e.size else [np.nan] * 3
        rows.append(dict(frac_edges=n_present[m] / E, e_median=q50, e_q05=q05, e_q95=q95, theta_used=theta[m],
                         contrib_present=theta[m] * e.mean() if e.size else np.nan,
                         share_of_weight=contrib[m] / contrib.sum(), top_contributor=top[m] / n_positive))
    return pd.DataFrame(rows), {"n_edges": int(E), "frac_zero_weight": 1 - n_positive / E}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="NONE")
    args = ap.parse_args()
    out = C.EVAL_DIR / "weights"
    out.mkdir(parents=True, exist_ok=True)

    from gene_graph.model import load_pt

    graph = load_pt(C.CACHE_DIR / "graph.pt")
    F, names = graph["edge_features"].numpy(), graph["weight_names"]
    final = json.load(open(C.MODELS_DIR / f"{args.model}.json"))
    if final["weight_names"] != names:
        raise SystemExit("evidence types of the model differ from the network cache")
    W, A = np.array(final["fold_weights"]), np.array(final["fold_restart_probs"])

    edges, glob = analyse(F, np.array(final["weights_clipped"]))
    df = pd.concat([pd.DataFrame({"evidence": names,
                                  "source": ["GeneMANIA" if n.endswith("_score") else "STRING" for n in names]}),
                    pd.DataFrame(fold_stats(W)), edges], axis=1)
    df.to_csv(out / "weight_analysis.csv", index=False)
    glob.update(model=args.model, epoch=final["epoch"], n_folds=len(W),
                restart_prob={k: float(v[0]) for k, v in fold_stats(A[:, None]).items()})
    json.dump(glob, open(out / "weight_global.json", "w"), indent=1)

    show = df[["evidence", "theta_used", "theta_mean", "theta_sd", "frac_edges", "share_of_weight"]].copy()
    show[["frac_edges", "share_of_weight"]] *= 100
    print(show.round(3).to_string(index=False))
    print(f"restart probability {A.mean():.3f} +- {A.std(ddof=1):.3f}; {100 * glob['frac_zero_weight']:.1f} % of the "
          f"edges have weight 0")


if __name__ == "__main__":
    main()
