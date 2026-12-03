"""
Trains one model on one cross-validation fold. Needs one large GPU: the transition matrix is a dense
19,820 x 19,820 matrix.

Per epoch: transition matrix from the current weights -> RWR from every training gene -> negative Pearson
correlation between RWR proximity and GestaltMatcher similarity over all pairs of training genes -> Adam step.
Every --eval_every epochs the validation genes are evaluated (Hits@k, Top-k; see model.validation_metrics).
Genes left out for a model are removed from training, validation, the search pool and the target matrix.

Output in results/runs/<model>/fold_<k>/: weights.json (weights and restart probability after every epoch),
metrics.csv (validation metrics), train_loss.csv and done.json (written last; finished runs are skipped).

    python scripts/03_train.py --model NONE --fold 1          # folds 1..10
    python scripts/03_train.py --task 7                        # task = model_index * 10 + (fold - 1), for job arrays
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

from gene_graph import config as C
from gene_graph.model import DEVICE, GeneGraph, PearsonLoss, full_precision, load_pt, pearson, rwr_rows, \
    validation_metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="model id from results/cache/models.json")
    ap.add_argument("--fold", type=int, help="1..10")
    ap.add_argument("--task", type=int, help="alternative to --model/--fold: model_index * 10 + fold - 1")
    ap.add_argument("--epochs", type=int, default=C.NUM_EPOCHS)
    ap.add_argument("--eval_every", type=int, default=50)
    args = ap.parse_args()
    full_precision()

    models = json.load(open(C.CACHE_DIR / "models.json"))["models"]
    if args.task is not None:
        spec, fold = models[args.task // C.NUM_FOLDS], args.task % C.NUM_FOLDS + 1
    else:
        spec = next((m for m in models if m["model_id"] == args.model), None)
        if spec is None or args.fold not in range(1, C.NUM_FOLDS + 1):
            raise SystemExit(f"give --model (one of {[m['model_id'] for m in models]}) and --fold 1..{C.NUM_FOLDS}")
        fold = args.fold
    out = C.RUNS_DIR / spec["model_id"] / f"fold_{fold}"
    if (out / "done.json").exists():
        print(f"{out} is already done")
        return
    out.mkdir(parents=True, exist_ok=True)

    graph = load_pt(C.CACHE_DIR / "graph.pt")
    gm = np.load(C.CACHE_DIR / "gm.npz")
    splits = json.load(open(C.CACHE_DIR / "splits.json"))
    N, k_ref = graph["num_nodes"], splits["n_pooled"]
    seed = C.TORCH_SEED + 1000 * fold
    torch.manual_seed(seed)
    np.random.seed(seed)

    # ---- data, without the genes left out for this model
    ex = set(spec["exclude_idx"])
    pooled = np.array([g for g in splits["pooled"] if g not in ex])
    test = [g for g in splits["test"] if g not in ex]
    tr, va = list(KFold(C.NUM_FOLDS, shuffle=True, random_state=C.K_FOLD_SEED).split(pooled))[fold - 1]
    train, val = pooled[tr].tolist(), pooled[va].tolist()

    keep = [(i, g) for i, g in enumerate(gm["gm_idx"].tolist()) if g not in ex]
    rows, nodes = [i for i, _ in keep], torch.tensor([g for _, g in keep], device=DEVICE)
    target = torch.zeros(N, N, device=DEVICE)
    target[nodes[:, None], nodes[None, :]] = torch.tensor(gm["gm_sim"][np.ix_(rows, rows)], device=DEVICE)
    pool = torch.zeros(N, dtype=torch.bool, device=DEVICE)
    pool[torch.tensor(pooled.tolist() + test, device=DEVICE)] = True

    train_t, val_t = torch.tensor(train, device=DEVICE), torch.tensor(val, device=DEVICE)
    loss_fn = PearsonLoss(target[train_t][:, train_t])
    val_target = target[val_t][:, val_t]
    print(f"{spec['model_id']} fold {fold}: {len(train)} training, {len(val)} validation genes; "
          f"left out: {', '.join(spec['exclude_genes']) or '-'}", flush=True)

    # ---- model: weights ~ N(1, 0.05), restart probability 0.5
    w0 = torch.normal(C.INIT_WEIGHT_MEAN, C.INIT_WEIGHT_SD, size=(len(graph["weight_names"]),), device=DEVICE)
    model = GeneGraph(graph, w0, C.INIT_RESTART_PROB)
    opt = torch.optim.Adam(model.parameters(), lr=C.LEARNING_RATE)

    E = args.epochs
    W, A, L = torch.zeros(E, w0.numel(), device=DEVICE), torch.zeros(E, device=DEVICE), torch.zeros(E, device=DEVICE)
    metrics, t0 = [], time.time()
    for epoch in range(E):
        model.train()
        opt.zero_grad()
        Q = rwr_rows(model(), model.restart_prob, train, k_ref)
        loss = loss_fn(Q[:, train_t])
        loss.backward()
        opt.step()
        L[epoch], W[epoch], A[epoch] = loss.detach(), model.weights.detach(), model.restart_prob.detach()
        del Q

        if epoch % args.eval_every == 0 or epoch == E - 1:
            model.eval()
            with torch.no_grad():
                R = rwr_rows(model(), model.restart_prob, val, k_ref)
                m = validation_metrics(R, val, target, pool)
                m["val_corr"] = pearson(R[:, val_t], val_target).item()
            metrics.append(dict(epoch=epoch, train_loss=float(L[epoch]), restart_prob=float(A[epoch]), **m))
            del R
            el = time.time() - t0
            print(f"epoch {epoch:5d}  loss {float(L[epoch]):.4f}  alpha {float(A[epoch]):.3f}  "
                  f"hits@20 {m['hits_at_20']:.3f}  ({el / (epoch + 1):.2f} s/epoch)", flush=True)

    W, A, L = W.cpu().numpy(), A.cpu().numpy(), L.cpu().numpy()
    json.dump({str(e): {"epoch": e, "restart_prob": round(float(A[e]), 4), "weights": [round(float(x), 5) for x in W[e]]}
               for e in range(E)}, open(out / "weights.json", "w"))
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame({"epoch": np.arange(E), "train_loss": L, "restart_prob": A}).to_csv(out / "train_loss.csv", index=False)
    json.dump({"model_id": spec["model_id"], "fold": fold, "epochs": E, "seed": seed, "n_train": len(train),
               "n_val": len(val), "excluded_genes": spec["exclude_genes"], "weight_names": graph["weight_names"],
               "minutes": (time.time() - t0) / 60}, open(out / "done.json", "w"), indent=1)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
