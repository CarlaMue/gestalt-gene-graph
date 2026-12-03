# Input data

None of the input data are part of this repository. The pipeline expects the following files:

```
data/
├── string/9606.protein.links.full.v12.0.txt.gz      STRING
├── genemania/
│   ├── identifier_mappings.txt                      GeneMANIA
│   ├── COMBINATION_WEIGHTS.DEFAULT_NETWORKS.BP_COMBINING.txt
│   └── networks/<Group>.<Network>.txt               one file per network listed in the weights file
├── string_and_genemania_network.tsv                 written by scripts/01_build_network.py
└── image_embeddings.csv                             GestaltMatcher encodings of the GMDB images
```

**STRING v12.0** – *Homo sapiens*, "protein network data (full network, incl. subscores per channel)" from
the download page at https://string-db.org. The file is read as it is.

**GeneMANIA** – human data release current on 2021-04-27 (https://genemania.org). Needed are the
identifier mappings, the combination-weights file of the default networks (biological-process combining) and
the network files it lists, named `<Group>.<Network>.txt` with spaces replaced by underscores (for example
`Physical_Interactions.<study>.txt`). Networks listed in the weights file but missing on disk are skipped.
`identifier_mappings.txt` is also used to map the UniProt ids of the SurveyDGP benchmark to gene symbols.

**GestaltMatcher Database (GMDB)** – available to researchers on request (https://db.gestaltmatcher.org). The
paper used GMDB as of June 2025: 9,324 images of patients with 685 different disease genes.
`image_embeddings.csv` has one row per image:

| column | content |
|---|---|
| `gene_name` | gene symbol of the causal gene |
| `encoding` | 512-dimensional GestaltMatcher facial phenotype descriptor as a JSON list, e.g. `[0.013, -0.27, ...]` |

**SurveyDGP** (common-disease benchmark of Ata et al. 2021) – clone https://github.com/sezinata/SurveyDGP
anywhere and pass the folder to `scripts/07_eval_common.py --survey_dir`.

## Format of the network file

`string_and_genemania_network.tsv` has one row per undirected gene pair and 24 columns: `gene1`, `gene2`, the
14 STRING columns (scores divided by 1000), the seven GeneMANIA group scores `<Group>_score` (each divided by
its maximum) and `genemania_score` (their sum). Of these, 18 are used as evidence types (see
`gene_graph/config.py`); the STRING combined score serves as a baseline.
