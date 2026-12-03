"""
All modelling choices are set here. Data and result folders default to
data/ and results/ in the repository and can be moved with the environment variables
GENE_GRAPH_DATA and GENE_GRAPH_RESULTS.
"""
import os
from pathlib import Path

# --------------------------------------------------------------------------------------- paths
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("GENE_GRAPH_DATA", REPO_ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("GENE_GRAPH_RESULTS", REPO_ROOT / "results"))

CACHE_DIR = RESULTS_DIR / "cache"            # parsed network, phenotype similarity, splits, model list
RUNS_DIR = RESULTS_DIR / "runs"              # one folder per (model, fold) training run
MODELS_DIR = RESULTS_DIR / "final_models"    # selected epoch and fold-mean weights per model
EVAL_DIR = RESULTS_DIR / "eval"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

NETWORK_TSV = DATA_DIR / "string_and_genemania_network.tsv"
EMBEDDINGS_CSV = DATA_DIR / "image_embeddings.csv"
GENEMANIA_DIR = DATA_DIR / "genemania"
IDENTIFIER_MAPPINGS = GENEMANIA_DIR / "identifier_mappings.txt"

# --------------------------------------------------------------------------------------- network
# Columns of the STRING "protein.links.full" file, in file order.
STRING_COLUMNS = [
    "neighborhood", "neighborhood_transferred", "fusion", "cooccurence", "homology",
    "coexpression", "coexpression_transferred", "experiments", "experiments_transferred",
    "database", "database_transferred", "textmining", "textmining_transferred", "combined_score",
]
# The seven GeneMANIA network groups. Each becomes one column "<group>_score".
GENEMANIA_GROUPS = [
    "Co-expression", "Co-localization", "Genetic Interactions", "Physical Interactions",
    "Pathway", "Predicted", "Shared protein domains",
]
# Columns of the network file that are not used as evidence types: the combined score is a baseline,
# neighborhood is zero for all human edges, homology is only used by STRING to compute the transferred
# channels, and genemania_score is just the sum of the GeneMANIA groups.
NOT_EVIDENCE = ["combined_score", "neighborhood", "homology", "genemania_score"]
EVIDENCE_TYPES = ([c for c in STRING_COLUMNS if c not in NOT_EVIDENCE]
                  + [f"{g}_score" for g in GENEMANIA_GROUPS])          # 18 evidence types
TEXT_MINING = ["textmining", "textmining_transferred"]

# --------------------------------------------------------------------------------------- training
LEARNING_RATE = 1e-3
NUM_EPOCHS = 2001                 # epochs 0..2000
NUM_FOLDS = 10
INIT_RESTART_PROB = 0.5
INIT_WEIGHT_MEAN, INIT_WEIGHT_SD = 1.0, 0.05

TORCH_SEED = 2                    # the seed of fold k is TORCH_SEED + 1000 * k
K_FOLD_SEED = 2
SPLIT_RANDOM_STATE = 1            # train / validation / test split of the GMDB genes
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.8, 0.1, 0.1

MAX_RWR_ITER = 50
RWR_TOL = 1e-4

# 99th percentile of all pairwise GestaltMatcher similarities between the 685 GMDB genes
GM_SIMILARITY_THRESHOLD = 0.3029

# Validation metrics used for the automatic epoch selection (select_epoch.py)
SELECTION_METRICS = ["hits_at_20", "hits_at_50", "num_top_20_phenotypes_threshold",
                     "num_top_50_phenotypes_threshold"]

# --------------------------------------------------------------------------------------- evaluation
# Restart probabilities tried for the untrained baselines (chosen on the phenotype-similarity objective only).
ALPHA_GRID = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]

# OMIM phenotypic series with a characteristic facial gestalt. Gene sets as used in the paper
FACIAL_SERIES = {
    "PS122470": {"name": "Cornelia de Lange syndrome",
                 "genes": ["NIPBL", "SMC1A", "SMC3", "RAD21", "HDAC8", "BRD4"]},
    "PS147920": {"name": "Kabuki syndrome", "genes": ["KMT2D", "KDM6A"]},
    "PS163950": {"name": "Noonan syndrome",
                 "genes": ["PTPN11", "NRAS", "RIT1", "PPP1CB", "SOS1", "SPRED2", "RAF1", "MRAS", "BRAF",
                           "SHOC2", "RRAS2", "KRAS", "SOS2", "LZTR1", "MAPK1"]},
    "PS135900": {"name": "Coffin-Siris syndrome",
                 "genes": ["ARID1B", "ARID1A", "DPF2", "ARID2", "SMARCD1", "SMARCC2", "SMARCE1", "SMARCA4",
                           "BICRA", "SMARCB1", "SOX11", "SOX4"]},
    "PS193500": {"name": "Waardenburg syndrome",
                 "genes": ["PAX3", "MITF", "KITLG", "EDNRB", "EDN3", "SOX10"]},
}

# Time-split test: genes first linked to a disorder after the network data were frozen (STRING v12.0,
# August 2023). Seeds are genes of the same disorder group that were published before that date.
NEW_GENE_CASES = {
    "NEW_SF3B3": {"name": "Craniofacial spliceosomopathy", "query": "SF3B3",
                  "seeds": ["SF3B2", "SF3B4", "PHF5A", "PUF60", "RNF113A"],
                  "reference": "Musante et al., Genome Med 2026"},
    "NEW_PPP2R5C": {"name": "Houge-Janssens syndrome spectrum", "query": "PPP2R5C",
                    "seeds": ["PPP2R5D", "PPP2R1A", "PPP2CA"],
                    "reference": "Verbinnen et al., AJHG 2025"},
    "NEW_SMARCA1": {"name": "X-linked NURF-related neurodevelopmental disorder", "query": "SMARCA1",
                    "seeds": ["BPTF", "SMARCA5"],
                    "reference": "Mirzaa et al., Nat Commun 2025"},
}
