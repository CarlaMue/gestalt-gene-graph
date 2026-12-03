"""
Disease gene recovery, following Ata et al. (2021).

Facial series: the genes of a disease are positives, all other nodes negatives. Stratified 3-fold cross-
validation (2 folds for diseases with fewer than 3 genes), repeated 10 times with different shuffles. RWR is
started from the training positives of a fold and all genes of the test fold are scored.

Common diseases: the five folds published with the survey (github.com/sezinata/SurveyDGP) are used as they
are. Survey node ids are mapped to UniProt ids (Data/protein-name_node-id.txt) and then to gene symbols (GeneMANIA identifier_mappings.txt).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


def make_splits(pos, universe, folds=3, repeats=10):
    pos = sorted(int(g) for g in pos)
    neg = sorted(set(int(u) for u in universe) - set(pos))
    n_folds = 2 if len(pos) < folds else folds
    genes = np.array(pos + neg)
    labels = np.array([1] * len(pos) + [0] * len(neg))
    splits = []
    for rep in range(repeats):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=rep)
        for fold, (tr, te) in enumerate(skf.split(genes, labels)):
            splits.append(dict(rep=rep, fold=fold, seeds=genes[tr][labels[tr] == 1], test=genes[te], y=labels[te]))
    return splits


def split_metrics(y, scores, top_frac=0.01):
    """AUC, AUC-PR and the share of positives among the top 1 % of the scored genes."""
    order = np.argsort(-scores, kind="stable")[:max(1, int(round(top_frac * len(y))))]
    return roc_auc_score(y, scores), average_precision_score(y, scores), float(y[order].sum() / y.sum())


def evaluate_network(score_fn, pos, universe, folds=3, repeats=10):
    """score_fn(list of seed arrays) -> RWR scores [n_sets, N]. Returns one row per split."""
    splits = make_splits(pos, universe, folds, repeats)
    S = score_fn([s["seeds"] for s in splits])
    rows = []
    for s, scores in zip(splits, S):
        auc, aupr, top1 = split_metrics(s["y"], scores[s["test"]])
        rows.append(dict(rep=s["rep"], fold=s["fold"], AUC=auc, AUPR=aupr, top1pct_recall=top1))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------- SurveyDGP folds
def _ints(path):
    with open(path) as f:
        return [int(line.strip()) for line in f]


def _survey_gene_names(survey_dir, identifier_mappings):
    node_to_uniprot = {}
    with open(Path(survey_dir) / "Data" / "protein-name_node-id.txt") as f:
        for line in f:
            uniprot, node = line.strip().split()
            node_to_uniprot[int(node)] = uniprot
    uniprot_to_gene = {}
    with open(identifier_mappings) as f:
        next(f)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 3 and parts[2] == "Gene Name":
                uniprot_to_gene[parts[0]] = parts[1]
    return {n: uniprot_to_gene.get(u) for n, u in node_to_uniprot.items()}


def load_survey_folds(survey_dir, identifier_mappings, g2c, n_folds=5):
    """{disease: {"idx": positive genes in our network, "folds": {k: dict(seed, test, labels)}}} and a
    DataFrame with the number of positives per disease."""
    folder = Path(survey_dir) / "Data" / "5-fold_cv"
    if not folder.is_dir():
        raise SystemExit(f"{folder} not found - clone https://github.com/sezinata/SurveyDGP and pass --survey_dir")
    node_to_gene = _survey_gene_names(survey_dir, identifier_mappings)
    diseases = sorted({f.split("IntAct")[0] for f in os.listdir(folder) if f.endswith("indicesofTestSet.txt")})
    out, report = {}, []
    for disease in diseases:
        folds, positives, in_graph = {}, set(), set()
        for k in range(1, n_folds + 1):
            pre = folder / f"{disease}IntAct1{k}"
            seed, test, labels = [], [], []
            for node, lab in zip(_ints(f"{pre}indicesofTrainSet.txt"), _ints(f"{pre}trainLabel.txt")):
                gene = node_to_gene.get(node)
                if gene is None:
                    continue
                if lab == 1:
                    positives.add(gene)
                    if gene in g2c:
                        seed.append(g2c[gene])
                        in_graph.add(g2c[gene])
            for node, lab in zip(_ints(f"{pre}indicesofTestSet.txt"), _ints(f"{pre}testLabel.txt")):
                gene = node_to_gene.get(node)
                if gene is None:
                    continue
                if lab == 1:
                    positives.add(gene)
                if gene in g2c:
                    test.append(g2c[gene])
                    labels.append(lab)
                    if lab == 1:
                        in_graph.add(g2c[gene])
            seed, labels = list(dict.fromkeys(seed)), np.array(labels, dtype=int)
            if not seed or len(set(labels.tolist())) < 2:
                print(f"  {disease} fold {k} skipped ({len(seed)} seeds, {len(set(labels.tolist()))} class(es) in the test set)")
                continue
            folds[k] = dict(seed=seed, test=np.array(test, dtype=int), labels=labels)
        report.append(dict(disease=disease, positives=len(positives), in_network=len(in_graph), folds_used=len(folds)))
        if folds:
            out[disease] = {"idx": sorted(in_graph), "folds": folds}
    return out, pd.DataFrame(report)


def evaluate_survey_folds(score_fn, folds):
    keys = sorted(folds)
    S = score_fn([folds[k]["seed"] for k in keys])
    rows = []
    for k, scores in zip(keys, S):
        f = folds[k]
        auc, aupr, top1 = split_metrics(f["labels"], scores[f["test"]])
        rows.append(dict(fold=k, AUC=auc, AUPR=aupr, top1pct_recall=top1))
    return pd.DataFrame(rows)
