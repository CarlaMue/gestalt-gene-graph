"""
Common diseases of the survey of Ata et al. (2021) with the survey's own 5-fold splits.
Needs a clone of https://github.com/sezinata/SurveyDGP and
results/eval/alpha_selection.csv (05_eval_facial.py).

All diseases are evaluated with the released model 'NONE' (trained on all GMDB genes); the baselines use the
restart probability selected for that model. RWR is started from the training positives of a fold and the
survey's test genes are scored.

Output in results/eval/: common_folds.csv (per fold), common_summary.csv (mean over the folds), common_genes.csv

    python scripts/07_eval_common.py --survey_dir ../SurveyDGP
"""
import argparse

import pandas as pd

from gene_graph import config as C
from gene_graph.model import full_precision, rwr_scores
from gene_graph.networks import BASELINES, Networks, read_alphas
from gene_graph.protocol import evaluate_survey_folds, load_survey_folds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--survey_dir", required=True, help="clone of the SurveyDGP repository")
    ap.add_argument("--identifier_mappings", default=str(C.IDENTIFIER_MAPPINGS))
    args = ap.parse_args()
    full_precision()
    C.EVAL_DIR.mkdir(parents=True, exist_ok=True)

    nets = Networks()
    diseases, genes = load_survey_folds(args.survey_dir, args.identifier_mappings, nets.g2c)
    gmdb = set(nets.gm_idx)
    genes["in_gmdb"] = [sum(g in gmdb for g in diseases[d]["idx"]) if d in diseases else 0 for d in genes.disease]
    genes.to_csv(C.EVAL_DIR / "common_genes.csv", index=False)
    print(genes.to_string(index=False))

    best = read_alphas(C.EVAL_DIR / "alpha_selection.csv")
    T_tr, _, a_tr = nets.trained("NONE")
    compared = {b: (nets.baseline(b)[0], best[(b, "NONE")]) for b in BASELINES} | {"TRAINED": (T_tr, a_tr)}

    folds, summary = [], []
    for disease, d in diseases.items():
        for name, (T, alpha) in compared.items():
            res = evaluate_survey_folds(lambda seeds: rwr_scores(T, alpha, seeds), d["folds"])
            folds.append(res.assign(disease=disease, network=name))
            summary.append({"disease": disease, "network": name, "alpha": alpha, "n_folds": len(res),
                            "AUC": res.AUC.mean(), "AUC_sd": res.AUC.std(), "AUPR": res.AUPR.mean(),
                            "AUPR_sd": res.AUPR.std()})
    pd.concat(folds).to_csv(C.EVAL_DIR / "common_folds.csv", index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(C.EVAL_DIR / "common_summary.csv", index=False)
    for m in ("AUC", "AUPR"):
        print(f"\n{m}\n" + summary.pivot(index="disease", columns="network", values=m).round(4).to_string())


if __name__ == "__main__":
    main()
