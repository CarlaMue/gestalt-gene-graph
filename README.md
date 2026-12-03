# Gene Graphs as a tool for identification of rare disease genes associated with facial phenotypes

Code for the project *Gene Graphs as a tool for identification of rare disease genes associated with facial
phenotypes*.

We integrate STRING v12.0 and GeneMANIA into one gene network with 18 evidence types per edge
(19,820 genes, 7.4 million edges). The edge weight is a learned combination of the evidence types,
w = max(0, Σ θ_m e_m). The weights θ and the restart probability α of a Random Walk with Restart (RWR) are
learned by gradient descent so that RWR proximity between genes correlates with the similarity of their
patients' faces, measured with GestaltMatcher on the GestaltMatcher Database (GMDB). The trained network is
evaluated on disease gene recovery for facial phenotypic series and common diseases, on the compactness of
phenotypic series in the network, and on genes whose disease association was published after the data cutoff.

## Contents

```
gene_graph/          the package
  config.py          all settings of the paper: evidence types, seeds, phenotypic series, new-gene cases
  build.py           STRING + GeneMANIA -> network file
  data.py            loading the network, GestaltMatcher embeddings -> gene similarity, gene split
  model.py           learnable network, RWR, loss, validation metrics
  networks.py        trained network and baselines for the evaluation, choice of α for the baselines
  protocol.py        cross-validation protocol for disease gene recovery (incl. the SurveyDGP folds)
  null_model.py      degree-matched null model, MDS
scripts/             the pipeline, numbered in the order in which it is run (each script has --help)
released/            trained models
data/README.md       which input data are needed and where to get them
```

## Installation

```bash
git clone https://github.com/CarlaMue/gestalt-gene-graph.git && cd gestalt-gene-graph
conda create -n gestalt-gene-graph python=3.11 && conda activate gestalt-gene-graph
pip install -e .
```

## Ranking candidate genes with the released network

With the network file (step 1 below) and `released/final_models/NONE.json`, RWR from a set of known disease
genes ranks all other genes:

```bash
python scripts/rank_candidates.py --seeds KMT2D KDM6A --top 30
python scripts/rank_candidates.py --seeds_file my_genes.txt --out ranking.csv
```

## Scripts

All outputs go to `results/` (set `GENE_GRAPH_RESULTS` / `GENE_GRAPH_DATA` to use other folders).

**1. Build the network** from the STRING and GeneMANIA files described in [data/README.md](data/README.md):

```bash
python scripts/01_build_network.py \
    --string data/string/9606.protein.links.full.v12.0.txt.gz --genemania data/genemania
```

**2. Prepare** the network cache, the GestaltMatcher similarities, the train/test split of the GMDB genes and
the list of models to train. Besides the model trained on all genes (`NONE`, the released network), there is
one model per facial phenotypic series and per new disease gene whose genes have GMDB images: those genes are
left out of training so that the evaluation of that disease does not use their faces.

```bash
python scripts/02_prepare.py --embeddings data/image_embeddings.csv
cat results/cache/series_report.csv        # genes per series in the network and in GMDB
```

**3. Train** every model on each of the 10 cross-validation folds. Each (model, fold) is an independent run
of 2,001 epochs on one GPU; finished runs are skipped when started again.

```bash
python scripts/03_train.py --model NONE --fold 1                  # a single run
```

**4. Select the epoch** of every model from the validation metrics (Hits@20/50 and Top-20/50, fold means) and
average the weights over the folds. Writes `results/final_models/<model>.json` and a plot of the selection.

```bash
python scripts/04_select_epoch.py
```

To skip steps 3 and 4, copy `released/final_models/*.json` to `results/final_models/`.

**5–9. Evaluate.** Step 5 also chooses the restart probability of the untrained baselines, which steps 6–8
reuse, so it has to run first.

```bash
python scripts/05_eval_facial.py                                  # facial phenotypic series
python scripts/06_eval_null_model.py                              # compactness vs. null model, MDS layouts
python scripts/07_eval_common.py --survey_dir ../SurveyDGP        # common diseases (Ata et al. 2021)
python scripts/08_eval_new_genes.py                               # time-split test
python scripts/09_analyse_weights.py                              # learned weights of the released network
```

**MDS Figure** (in `results/figures/`):

```bash
python scripts/make_mds_figure.py
```