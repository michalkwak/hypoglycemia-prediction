# Hypoglycemia prediction from CGM data

Code for the bachelor's thesis *Evaluation Practices in Machine Learning for Hypoglycemia Prediction from Continuous Glucose Monitoring Data* (University of Helsinki, 2026).

Experiments on the CITY trial data (153 adolescents and young adults with type 1 diabetes, Dexcom G5):

1. **Replication** of the bidirectional LSTM of Shao et al. (JMIR Med Inform 2024;12:e56909), compared with the paper's results.
2. **Comparison** of Dave et al.'s random forest (J Diabetes Sci Technol 2021;15(4):842-855) with the BiLSTM on identical prediction times, labels and participants, widened to a grid of input representation (engineered features, features + context, raw 6 h + context) x model family (logistic regression, random forest, XGBoost, BiLSTM), with last-reading and slope-extrapolation references, night-time and severe subgroups, calibration, and an alarm simulation with participant-bootstrap CIs.
3. **Cross-validation** of the comparison: five-fold participant-level cross-validation of every model, with pooled out-of-fold and per-fold results.

## Repo structure

```
src/cgmhypo/            the package
  city.py               loading and cleaning the CITY tables
  replace_bg.py         loading and cleaning the REPLACE-BG tables (external validation cohort)
  series.py             segments, prediction times, labels, participant split, episodes
  features.py           Dave et al.'s features
  bilstm.py             Shao et al.'s BiLSTM, GPU window batching, training loop
  tabular.py            random forest, XGBoost and logistic regression with fixed settings
  metrics.py            AUC (DeLong), AP, operating points, participant bootstrap
  alarms.py             replaying scores as a real-time alarm
  published.py          numbers copied from the papers
  replication/          experiment 1: data, evaluation tables, figures
  comparison/           experiment 2: data, model grid, training, evaluation, alarm simulation, figures
scripts/                command-line entry points that train, evaluate and write results
notebooks/              report notebooks that display the results
  archive/              earlier exploration (OhioT1DM LSTM, Manchester features and random forest)
data/                   raw and processed data (not in git)
results/                models, predictions, tables and figures (not in git)
```

## Setup

```{python}
pip install -e .
```

Install the PyTorch build that matches your GPU first (see pytorch.org); `pip install -e .` does not replace an existing torch.

## Data

The CITY data are publicly available from the Jaeb Center for Health Research (study "CITY": *A Randomized Clinical Trial to Assess the Efficacy and Safety of Continuous Glucose Monitoring in Young Adults 14-<25 with Type 1 Diabetes*). The data are not included in this repository. Instead, download the study's release from the Jaeb Center's [public datasets page](https://public.jaeb.org/datasets/diabetes) and put its `Data Tables` folder at `data/CITY/Data Tables/`. Other locations can be set with the `CGM_DATA_DIR` and `CGM_RESULTS_DIR` environment variables.

The external validation cohort, REPLACE-BG (Aleppo et al., Diabetes Care 2017), is available from the same page. Put its `Data Tables` folder at `data/REPLACE-BG/Data Tables/`.

The source of the data is the CITY Study Group, but the analyses, content and conclusions presented herein are solely the responsibility of the authors and have not been reviewed or approved by the CITY Study Group.

## Tests

```{python}
pip install -e ".[test]"
pytest
```

The tests use small synthetic series and do not need the CITY data. They check the segmenting and windowing (no window crosses a gap or participant), the labels, the participant split, the features (no look-ahead), the metrics against scikit-learn, the alarm replay, and that the BiLSTM is standardised with training participants only. GitHub Actions runs them on every push and pull request.

## Running

```{python}
python scripts/replicate_shao.py      # experiment 1 -> results/shao_replication_seed42/
python scripts/compare_models.py      # experiment 2 -> results/comparison_seed42/
python scripts/cross_validate.py      # experiment 3 -> results/cross_validation_seed42/
```

**Seeds:** One seed for the participant split, the folds, model initialisation and training order, the tree ensembles and the bootstrap resamples (`src/cgmhypo/settings.py`). Every experiment uses seed 42, the seed of the exploratory runs, the thesis and the paper plans. Every script takes `--seed`, and results go to `results/<experiment>_seed<N>/`. A folder records its seed and refuses another, so results of different seeds do not get mixed. The tables, figures and logs of the exploratory runs are archived in `archive/exploration_seed42/`.

The thesis experiment (`docs/analysis_plan_thesis.md`) is one command. It trains the random forest, BiLSTM, XGBoost and logistic regression on three targets (about 2.5 h, mostly the BiLSTM on the GPU) and writes to `results/comparison_seed42/`, shown by `notebooks/thesis_results.ipynb`:

```
python scripts/compare_models.py --thesis
```

5-fold CV on every model: The BiLSTM part (about 40 min per target and fold on the GPU) and the tabular part (about 3 h on the CPU) can run as two processes at the same time:

```
python scripts/cross_validate.py --models bilstm --train-only
python scripts/cross_validate.py --models tabular --train-only
python scripts/cross_validate.py --models                         # evaluate once both have finished
```

Both scripts skip models whose predictions already exist and resume interrupted BiLSTM runs from their last epoch. `--smoke` runs a quick end-to-end check on a few participants. `--help` lists the other options.

One BiLSTM epoch takes about 3.5 min on an RTX 3060 laptop GPU; a run takes 30-60 min. The tabular models take 1-10 min per target (XGBoost on the GPU if available); evaluation runs on 8 CPU processes.

## Citation and licence

The code is released under the MIT licence (`LICENSE`). If you use it, please cite it using `CITATION.cff` (GitHub shows it under "Cite this repository").
