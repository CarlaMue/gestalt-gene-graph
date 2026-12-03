# Released models and results

`final_models/` holds the trained models of the paper, written by `scripts/04_select_epoch.py`:

| file | model |
|---|---|
| `NONE.json` | **the released network**, trained on all GMDB genes (epoch 1550) |
| `PS122470.json`, `PS147920.json`, ... | trained without the GMDB genes of one facial phenotypic series (used to evaluate that series) |

Each file contains

- `weights_clipped` – fold-mean weight per evidence type with negative values set to 0; used in all evaluations
- `restart_prob` – fold-mean restart probability α
- `weight_names` – the evidence types in the same order as the weights
- `epoch`, `weights_raw`, `weights_std`, `fold_weights`, `fold_restart_probs`, `excluded_genes`

To evaluate without training, copy the files to `results/final_models/` after `scripts/02_prepare.py` and
continue with step 5 of the main README.

`results/` holds the result tables behind the paper (`facial_summary.csv`, `common_summary.csv`,
`null_model_results.csv`, `new_genes/ranks.csv`, `weights/weight_analysis.csv`) for comparison with a re-run.
