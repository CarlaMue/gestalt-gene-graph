"""
Chooses the epoch of every model from the validation metrics of its 10 folds and averages the weights.

Rule: for each selection metric (Hits@20, Hits@50, Top-20, Top-50) take the fold-mean curve, smooth it over
3 evaluated epochs, subtract epoch 0 and divide by the best gain, giving n_m(e) in [0, 1]. The shortfall of an
epoch is max_m (1 - n_m(e)), i.e. how far it is from the best value of the worst metric. The chosen epoch is
the earliest one whose shortfall is within 0.01 of the minimum.

Output in results/final_models/: <model>.json (epoch, restart probability, fold-mean weights as trained and
with negative values set to 0, the weights of every fold), <model>_epoch_selection.csv/.png, summary.csv.

    python scripts/04_select_epoch.py [--models NONE PS147920]
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gene_graph import config as C


def choose_epoch(curves, smooth=3, tol=0.01):
    """curves: fold-mean metrics indexed by epoch (higher = better). Returns (epoch, normalised gains, shortfall)."""
    gains = curves.sort_index() - curves.sort_index().iloc[0]
    if smooth > 1:
        gains = gains.rolling(smooth, center=True, min_periods=1).mean()
    best = gains.max()
    used = [m for m in curves.columns if best[m] > 1e-12]
    if not used:
        raise ValueError("none of the selection metrics improved over epoch 0")
    norm = gains[used] / best[used]
    shortfall = (1 - norm).max(axis=1)
    return int(shortfall[shortfall <= shortfall.min() + tol].index.min()), norm, shortfall


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", help="default: all models in results/cache/models.json")
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--tol", type=float, default=0.01)
    args = ap.parse_args()
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    specs = {m["model_id"]: m for m in json.load(open(C.CACHE_DIR / "models.json"))["models"]}
    summary = []
    for mid in args.models or list(specs):
        folds = [C.RUNS_DIR / mid / f"fold_{k}" for k in range(1, C.NUM_FOLDS + 1)]
        missing = [f.name for f in folds if not (f / "done.json").exists()]
        if missing:
            raise SystemExit(f"{mid}: {', '.join(missing)} not finished")
        metrics = pd.concat([pd.read_csv(f / "metrics.csv") for f in folds])
        curves = metrics.groupby("epoch")[C.SELECTION_METRICS].mean()
        epoch, norm, shortfall = choose_epoch(curves, args.smooth, args.tol)

        at = [json.load(open(f / "weights.json"))[str(epoch)] for f in folds]
        W, A = np.array([a["weights"] for a in at]), np.array([a["restart_prob"] for a in at])
        names = json.load(open(folds[0] / "done.json"))["weight_names"]
        final = {"model_id": mid, "excluded_genes": specs[mid]["exclude_genes"], "epoch": epoch,
                 "restart_prob": float(A.mean()), "restart_prob_std": float(A.std()),
                 "weights_clipped": np.clip(W.mean(0), 0, None).tolist(),     # used in all evaluations
                 "weights_raw": W.mean(0).tolist(), "weights_std": W.std(0).tolist(),
                 "weight_names": names, "fold_weights": W.tolist(), "fold_restart_probs": A.tolist(),
                 "selection_metrics": C.SELECTION_METRICS, "smooth": args.smooth, "tol": args.tol}
        json.dump(final, open(C.MODELS_DIR / f"{mid}.json", "w"), indent=1)

        table = curves.join(norm.add_prefix("norm_")).join(shortfall.rename("shortfall"))
        table["selected"] = table.index == epoch
        table.to_csv(C.MODELS_DIR / f"{mid}_epoch_selection.csv")
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        for m in norm.columns:
            ax[0].plot(norm.index, norm[m], label=m)
        ax[0].set(xlabel="epoch", ylabel="normalised gain", title=mid)
        ax[0].legend(fontsize=7)
        ax[1].plot(shortfall.index, shortfall, color="k")
        ax[1].set(xlabel="epoch", ylabel="shortfall")
        for a in ax:
            a.axvline(epoch, color="r", ls="--")
        fig.tight_layout()
        fig.savefig(C.MODELS_DIR / f"{mid}_epoch_selection.png", dpi=150)
        plt.close(fig)

        sel = metrics[metrics.epoch == epoch]
        summary.append({"model_id": mid, "epoch": epoch, "restart_prob_mean": A.mean(), "restart_prob_std": A.std(),
                        **{f"{m}_mean": sel[m].mean() for m in C.SELECTION_METRICS}})
        print(f"{mid}: epoch {epoch}, alpha {A.mean():.3f} +- {A.std():.3f}")
    pd.DataFrame(summary).to_csv(C.MODELS_DIR / "summary.csv", index=False)


if __name__ == "__main__":
    main()
