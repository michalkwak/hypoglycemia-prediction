# Exploratory runs (seed 42), archived

These are the results of the exploratory phase, 16-18 October 2026. All of them come from one participant split (seed 42, 107/23/23 participants) of the CITY data. They were seen before the thesis and paper analysis plans were written (`docs/analysis_plan_thesis.md`, `docs/analysis_plan_paper.md`). The thesis experiment uses the same seed (42), so the same split; its results therefore come from the split these exploratory results were seen on.

**Kept:** every table, figure, log and per-epoch training history, plus the weights of the replicated Shao BiLSTM.

**Removed** (large and reproducible): predictions, the other model weights, and cached bootstrap resamples.

The code on branch `comparison` reproduces these numbers with `--seed 42` from the original predictions. This was checked on 26 October 2026: the recomputed tables were identical.

## Contents

| Folder | What it is |
|---|---|
| `shao_replication_seed42/` | Replication of Shao et al.'s BiLSTM with their protocol (`scripts/replicate_shao.py`) |
| `comparison_seed42/` | Dave's random forest vs. Shao's BiLSTM on six targets, the model grid, alarm simulations (`scripts/compare_models.py`) |

## Evidence: Shao et al.'s training recipe is unstable on CITY

This is the evidence for the statement in the thesis that Shao et al.'s training recipe had to be modified.

**Shao et al.'s recipe** (RMSprop, learning rate 0.001, batch size 64, no gradient clipping, early stopping on development accuracy with patience 10). Source: `shao_replication_seed42/early_stop_val_accuracy/history.csv` and `training_curves.png`.

| Epoch | 1 | 2 | 5 | 10 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 21 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Training loss | 0.068 | 0.067 | 0.070 | 0.073 | 0.074 | 0.082 | 0.088 | 0.127 | **0.141** | 0.114 | 0.109 | 0.076 |
| Development loss | 0.082 | 0.076 | 0.079 | 0.079 | 0.077 | 0.082 | 0.088 | 0.084 | 0.077 | 0.082 | 0.103 | 0.093 |

- The training loss did not decrease after epoch 2 and doubled between epochs 12 and 16. A training loss that rises is not overfitting, so the optimisation itself became unstable.
- Early stopping still selected a usable model (epoch 11, development accuracy 0.9709). The replication results in `auc_comparison_with_shao.csv` come from that model.
- **Likely cause:** one CITY epoch has about 74,000 updates of batch size 64, against about 1,600 for Shao et al.'s 100,879 training samples. At a constant learning rate, the model takes about 47 times more steps per epoch than in the paper.
- This run was trained before gradient logging was added, so its gradient norms were not recorded.

**The stabilised recipe** keeps the model, data, optimiser and batch size, and adds gradient-norm clipping at 1.0, learning-rate reduction (x0.3 after each epoch without a lower development loss) and early stopping on development loss (patience 4). Source: `comparison_seed42/bilstm/at_30/history.csv`.

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Learning rate | 1e-3 | 1e-3 | 1e-3 | 3e-4 | 3e-4 | 9e-5 | 2.7e-5 | 1e-5 |
| Largest gradient norm in the epoch | 181 | **1,837** | 1,159 | 223 | 51 | 22 | 84 | 127 |
| Training loss | 0.064 | 0.064 | 0.065 | 0.063 | 0.063 | 0.062 | 0.062 | 0.062 |

- Single-batch gradient norms reached 1,837 at the original learning rate. Occasional very large gradients (exploding gradients) are a known failure of recurrent networks, and gradient clipping is the standard remedy (Pascanu et al., 2013).
- With clipping and learning-rate reduction, the training loss decreased steadily.
- The same happens for every target. The largest single-batch gradient norm (before clipping) in each run:

  | Target | within_15_30 | at_30 | within_0_30 | within_30_45 | within_0_15 | within_45_60 |
  |---|---|---|---|---|---|---|
  | Largest gradient norm | 469 | 1,837 | 39,391 | 186,932 | 243,302 | 9,247,606 |

  The training loss decreased in every run. Sources: each `comparison_seed42/bilstm/<target>/history.csv` and `comparison_seed42/bilstm_training_summary.csv` (share of clipped steps).

**Suggested wording:** "With Shao et al.'s training settings, training on CITY was unstable: the training loss rose from 0.067 to 0.141 between epochs 2 and 16. CITY yields about 47 times more updates per epoch than Shao et al.'s data set. Gradient norms of single batches reached values from several hundred to several million, so gradient clipping and a decreasing learning rate were added, and early stopping used the development loss."

## Other exploratory findings (seed 42)

The full write-up is in `docs/archive/project_summary.md`. The notebooks that displayed these results are in `notebooks/archive/`. They read `results/*_seed42/`, which was removed, so they no longer run as they are.
