"""
Construction of the integrated STRING + GeneMANIA network.

1. STRING (protein.links.full) is read with all evidence channels.
2. Every GeneMANIA network listed in the combination-weights file is mapped to Ensembl protein ids,
   multiplied by its GeneMANIA network weight and summed within its group (co-expression, pathway, ...).
3. STRING and the seven group scores are joined on the protein pair (missing evidence = 0).
4. Protein pairs are mapped to gene symbols; pairs that end up on the same gene pair are collapsed
   to one undirected edge, keeping the maximum of every column. Self-loops are dropped.
5. Scores are rescaled: STRING / 1000, each GeneMANIA group / its maximum.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

GENEMANIA_SCORE_COLUMNS = [f"{g}_score" for g in C.GENEMANIA_GROUPS]


def read_identifier_mappings(path):
    """GeneMANIA identifier_mappings.txt: preferred id, alternative name and its source."""
    return pd.read_csv(path, sep="\t", names=["preferred", "name", "source"], dtype=str)


def load_string(path):
    """STRING links with all evidence channels."""
    df = pd.read_csv(path, sep=" ", header=0, names=["protein1", "protein2"] + C.STRING_COLUMNS)
    for col in ("protein1", "protein2"):
        df[col] = df[col].str.replace("9606.", "", regex=False)
    return df


def _map_network(raw, preferred_to_ensp):
    """All combinations of the Ensembl proteins of gene A and gene B, scored with the GeneMANIA weight."""
    a = raw.merge(preferred_to_ensp.rename(columns={"preferred": "Gene_A", "name": "protein1"}), on="Gene_A")
    ab = a.merge(preferred_to_ensp.rename(columns={"preferred": "Gene_B", "name": "protein2"}), on="Gene_B")
    return ab[["protein1", "protein2"]].assign(score=ab["Weight"].to_numpy())


def genemania_group_scores(weights_file, network_dir, ids):
    """One DataFrame (protein1, protein2, <group>_score) per GeneMANIA group.

    The weights file lists the networks of the default combination together with their weight.
    """
    preferred_to_ensp = ids.loc[ids.source == "Ensembl Protein ID", ["preferred", "name"]]
    groups, current, parts = {}, None, []

    def flush():
        merged = pd.concat(parts).groupby(["protein1", "protein2"], as_index=False).sum()
        groups[current] = merged.rename(columns={"score": f"{current}_score"})

    with open(weights_file) as f:
        next(f)                                                     # header
        for line in f:
            group, name, weight = line.strip().split("\t")
            path = Path(network_dir) / f"{group.replace(' ', '_')}.{name.replace(' ', '_')}.txt"
            if not path.exists():
                continue
            raw = pd.read_csv(path, sep="\t", header=0, names=["Gene_A", "Gene_B", "Weight"],
                              dtype={"Gene_A": str, "Gene_B": str}, float_precision="round_trip")
            mapped = _map_network(raw, preferred_to_ensp)
            if mapped.empty:
                continue
            mapped["score"] *= float(weight)
            mapped = mapped.groupby(["protein1", "protein2"], as_index=False).sum()
            if group != current:
                if current and parts:
                    flush()
                    parts = []
                current = group
            parts.append(mapped)
    if current and parts:
        flush()
    return groups


def merge_string_genemania(string_df, groups):
    """Outer join of STRING with the GeneMANIA group scores; evidence that is missing on an edge becomes 0."""
    merged = string_df
    for g in C.GENEMANIA_GROUPS:
        merged = merged.merge(groups[g], on=["protein1", "protein2"], how="outer")
    score_cols = C.STRING_COLUMNS + GENEMANIA_SCORE_COLUMNS
    merged[score_cols] = merged[score_cols].fillna(0)
    return merged


def ensembl_to_symbol(ids):
    """Ensembl protein id -> gene symbol, going through the GeneMANIA preferred id."""
    ens_to_pref = ids[ids.source == "Ensembl Protein ID"].set_index("name")["preferred"].to_dict()
    pref_to_symbol = ids[ids.source == "Gene Name"].set_index("preferred")["name"].to_dict()
    return {e: pref_to_symbol[p] for e, p in ens_to_pref.items() if pref_to_symbol.get(p)}


def collapse_to_genes(df, ens_to_symbol):
    """Map protein pairs to gene pairs and keep one undirected edge per gene pair (maximum per column)."""
    df = df.assign(gene1=df["protein1"].map(ens_to_symbol), gene2=df["protein2"].map(ens_to_symbol))
    df = df.dropna(subset=["gene1", "gene2"])
    df = df[df["gene1"] != df["gene2"]]
    a, b = df["gene1"].to_numpy(), df["gene2"].to_numpy()
    df = df.assign(gene1=np.where(a < b, a, b), gene2=np.where(a < b, b, a))
    score_cols = C.STRING_COLUMNS + GENEMANIA_SCORE_COLUMNS
    return df.groupby(["gene1", "gene2"], as_index=False)[score_cols].max()


def rescale(df):
    """STRING scores to [0, 1] (they are given as 0..1000), GeneMANIA groups divided by their maximum."""
    df = df.copy()
    for col in GENEMANIA_SCORE_COLUMNS:
        if df[col].max() > 0:
            df[col] = df[col] / df[col].max()
    df["genemania_score"] = df[GENEMANIA_SCORE_COLUMNS].sum(axis=1)
    for col in C.STRING_COLUMNS:
        df[col] = df[col] / 1000.0
    return df


def build_network(string_file, genemania_dir, weights_file=None, mapping_file=None, log=print):
    genemania_dir = Path(genemania_dir)
    weights_file = weights_file or genemania_dir / "COMBINATION_WEIGHTS.DEFAULT_NETWORKS.BP_COMBINING.txt"
    mapping_file = mapping_file or genemania_dir / "identifier_mappings.txt"
    network_dir = genemania_dir / "networks"
    if not network_dir.is_dir():                     # network files may also lie directly in the folder
        network_dir = genemania_dir

    ids = read_identifier_mappings(mapping_file)
    log("reading STRING ...")
    string_df = load_string(string_file)
    log(f"  {len(string_df):,} protein pairs")
    log("reading GeneMANIA networks ...")
    groups = genemania_group_scores(weights_file, network_dir, ids)
    missing = [g for g in C.GENEMANIA_GROUPS if g not in groups]
    if missing:
        raise SystemExit(f"no network found for the GeneMANIA group(s) {missing} in {network_dir}")
    for g, d in groups.items():
        log(f"  {g}: {len(d):,} protein pairs")
    merged = merge_string_genemania(string_df, groups)
    del string_df, groups
    log("mapping proteins to genes ...")
    net = rescale(collapse_to_genes(merged, ensembl_to_symbol(ids)))
    n_genes = pd.concat([net.gene1, net.gene2]).nunique()
    log(f"  {n_genes:,} genes, {len(net):,} edges")
    return net
