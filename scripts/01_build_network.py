"""
Builds data/string_and_genemania_network.tsv from the STRING and GeneMANIA downloads (see data/README.md).
    python scripts/01_build_network.py \
        --string data/string/9606.protein.links.full.v12.0.txt.gz --genemania data/genemania
"""
import argparse

from gene_graph import config as C
from gene_graph.build import build_network


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--string", required=True, help="STRING protein.links.full file (human, v12.0)")
    ap.add_argument("--genemania", default=str(C.GENEMANIA_DIR),
                    help="folder with identifier_mappings.txt, the combination-weights file and the network files")
    ap.add_argument("--weights_file", default=None,
                    help="default: <genemania>/COMBINATION_WEIGHTS.DEFAULT_NETWORKS.BP_COMBINING.txt")
    ap.add_argument("--out", default=str(C.NETWORK_TSV))
    args = ap.parse_args()

    net = build_network(args.string, args.genemania, weights_file=args.weights_file)
    net.to_csv(args.out, sep="\t", index=False)
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
