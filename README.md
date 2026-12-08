<div align="center">

# cgmhypo

**Evaluation practices in machine learning for hypoglycaemia prediction from continuous glucose monitoring data**

[![DOI](https://zenodo.org/badge/github/1404299238.svg)](https://doi.org/10.5281/zenodo.24987555)
[![tests](https://github.com/michalkwak/hypoglycemia-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/michalkwak/hypoglycemia-prediction/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)](https://xgboost.ai)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
<br>
[![Data: CITY](https://img.shields.io/badge/data-CITY%20(Jaeb)-8A2BE2)](https://public.jaeb.org/datasets/diabetes)
[![External: REPLACE-BG](https://img.shields.io/badge/external-REPLACE--BG-8A2BE2)](https://public.jaeb.org/datasets/diabetes)
[![Thesis](https://img.shields.io/badge/thesis-University%20of%20Helsinki%202026-002F6C)](#citation)
[![Last commit](https://img.shields.io/github/last-commit/michalkwak/hypoglycemia-prediction)](https://github.com/michalkwak/hypoglycemia-prediction/commits/main)

[Experiments](#experiments) |
[Results](#results) |
[Quick start](#quick-start) |
[Data](#data) |
[Reproducing](#reproducing-the-experiments) |
[Citation](#citation)

</div>

---

Code for the bachelor's thesis *Evaluation Practices in Machine Learning for Hypoglycemia Prediction from Continuous Glucose Monitoring Data* (University of Helsinki, 2026). Is a deep network better than a random forest at predicting hypoglycaemia, or does it only look better because of how it was evaluated? This repository compares the two on identical prediction times, labels and participants, with participant-level cross-validation, bootstrap confidence intervals, an alarm simulation and external validation.

<p align="center">
  <img src="docs/figures/cv_model_grid_within_0_30.png" width="85%" alt="AUC and average precision of every model with participant-bootstrap 95% confidence intervals, from five-fold cross-validation">
  <br>
  <em>Every model on CITY, pooled out-of-fold predictions from five-fold participant-level cross-validation (hypoglycaemia within 30 min, participant-bootstrap 95 % CIs).</em>
</p>

## Experiments

Data: the CITY trial (153 adolescents and young adults with type 1 diabetes, Dexcom G5).

| # | Experiment | What it does | Script |
|---|---|---|---|
| 1 | **Replication** | Bidirectional LSTM of Shao et al. (*JMIR Med Inform* 2024;12:e56909), compared with the paper's results | `scripts/replicate_shao.py` |
| 2 | **Comparison** | Dave et al.'s random forest (*J Diabetes Sci Technol* 2021;15(4):842-855) vs. the BiLSTM, widened to a grid of input representation × model family, with references, subgroups, calibration and an alarm simulation | `scripts/compare_models.py` |
| 3 | **Cross-validation** | Five-fold participant-level cross-validation of every model, with pooled out-of-fold and per-fold results | `scripts/cross_validate.py` |
| 4 | **External validation** | Models trained on CITY applied unchanged to REPLACE-BG (226 adults on insulin pumps, Dexcom G4) | `scripts/external_validate.py` |

**Model grid (experiment 2):**

| | Engineered features (Dave) | Features + context | Raw 6 h + context |
|---|:---:|:---:|:---:|
| Logistic regression | ✓ | ✓ | ✓ |
| Random forest | ✓ | ✓ | ✓ |
| XGBoost | ✓ | ✓ | ✓ |
| BiLSTM (Shao) | | | ✓ |
| *References:* last reading, slope extrapolation | | | |

Every model is also evaluated on night-time and severe-hypoglycaemia subgroups, for calibration, and as a real-time alarm with participant-bootstrap CIs.

## Results

From five-fold participant-level cross-validation on CITY (seed 42, fixed model settings). Full write-up: [docs/results_cross_validation.md](docs/results_cross_validation.md).

- **Model family matters less than the inputs and the target.** All learned models on Dave's features or raw readings lie within 0.7 AUC points of each other at 0-30 min (97.57 to 98.19). The tree models beat the BiLSTM at 45-60 min.
- **The BiLSTM is equivalent to the random forest and XGBoost** on average precision, and differs from them by less than the margin on false alarms.
- **The random forest gives about 2 fewer false alarms per patient-day** than slope extrapolation.

| Comparison | Endpoint | Difference | 95 % CI | Decision |
|---|---|---:|---|---|
| BiLSTM − random forest (Dave) | Average precision (points) | +0.07 | −0.42 to 0.54 | equivalent |
| BiLSTM − random forest (Dave) | False alarms / patient-day | −0.22 | −0.27 to −0.16 | small difference |
| BiLSTM − XGBoost (Dave features) | Average precision (points) | −0.13 | −0.59 to 0.33 | equivalent |
| BiLSTM − XGBoost (Dave features) | False alarms / patient-day | −0.07 | −0.13 to −0.01 | small difference |
| Random forest (Dave) − slope extrapolation | False alarms / patient-day | −2.11 | −2.32 to −1.87 | different |

<p align="center">
  <img src="docs/figures/cv_primary_endpoints.png" width="100%" alt="Paired differences on the primary endpoints with 95% and 99% confidence intervals and the equivalence margins">
  <br>
  <em>Primary comparisons, first minus second model (thick: 95 % CI, thin: 99 % CI; grey: equivalence margin).</em>
</p>

<sub>Target: any reading below 70 mg/dL in the next 30 min, at prediction times with a current reading of at least 70 mg/dL. False alarms are measured where 70 % of episodes are detected at least 15 min ahead. Margins: 3 AP points and 0.25 false alarms per patient-day. Methods: [docs/analysis_plan_paper.md](docs/analysis_plan_paper.md).</sub>

## Quick start

```bash
git clone https://github.com/michalkwak/hypoglycemia-prediction.git
cd hypoglycemia-prediction
pip install -e .
```

Install the PyTorch build that matches your GPU first (see [pytorch.org](https://pytorch.org/get-started/locally/)); `pip install -e .` does not replace an existing torch. For the report notebooks use `pip install -e ".[notebooks]"`.

## Data

The data are not included in this repository. Both cohorts are publicly available from the Jaeb Center for Health Research's [public datasets page](https://public.jaeb.org/datasets/diabetes).

| Cohort | Role | Participants | Sensor | Put `Data Tables` at |
|---|---|---|---|---|
| **CITY** (*A Randomized Clinical Trial to Assess the Efficacy and Safety of Continuous Glucose Monitoring in Young Adults 14-<25 with Type 1 Diabetes*) | development | 153 adolescents and young adults | Dexcom G5 | `data/CITY/Data Tables/` |
| **REPLACE-BG** (Aleppo et al., *Diabetes Care* 2017) | external validation | 226 adults on insulin pumps | Dexcom G4 | `data/REPLACE-BG/Data Tables/` |

Other locations can be set with the `CGM_DATA_DIR` and `CGM_RESULTS_DIR` environment variables.

> The source of the data is the CITY Study Group, but the analyses, content and conclusions presented herein are solely the responsibility of the authors and have not been reviewed or approved by the CITY Study Group.

## Reproducing the experiments

```bash
python scripts/replicate_shao.py      # experiment 1 -> results/shao_replication_seed42/
python scripts/compare_models.py      # experiment 2 -> results/comparison_seed42/
python scripts/cross_validate.py      # experiment 3 -> results/cross_validation_seed42/
python scripts/external_validate.py   # experiment 4 -> results/external_validation_seed42/
```

`--smoke` runs a quick end-to-end check on a few participants; `--help` lists the other options. Both training scripts skip models whose predictions already exist and resume interrupted BiLSTM runs from their last epoch.

<details>
<summary><b>Thesis experiment</b> (one command, about 2.5 h)</summary>

The thesis experiment ([docs/analysis_plan_thesis.md](docs/analysis_plan_thesis.md)) trains the random forest, BiLSTM, XGBoost and logistic regression on three targets (mostly the BiLSTM on the GPU) and writes to `results/comparison_seed42/`, shown by `notebooks/thesis_results.ipynb`:

```bash
python scripts/compare_models.py --thesis
```

</details>

<details>
<summary><b>Cross-validation in parallel</b> (GPU and CPU at the same time)</summary>

The BiLSTM part (about 40 min per target and fold on the GPU) and the tabular part (about 3 h on the CPU) can run as two processes at the same time:

```bash
python scripts/cross_validate.py --models bilstm --train-only
python scripts/cross_validate.py --models tabular --train-only
python scripts/cross_validate.py --models                         # evaluate once both have finished
```

</details>

<details>
<summary><b>Seeds</b></summary>

One seed sets the participant split, the folds, model initialisation and training order, the tree ensembles and the bootstrap resamples (`src/cgmhypo/settings.py`). Every experiment uses seed 42, the seed of the exploratory runs, the thesis and the paper plans. Every script takes `--seed`, and results go to `results/<experiment>_seed<N>/`. A folder records its seed and refuses another, so results of different seeds do not get mixed. The tables, figures and logs of the exploratory runs are archived in `archive/exploration_seed42/`.

</details>

<details>
<summary><b>Runtime</b></summary>

One BiLSTM epoch takes about 3.5 min on an RTX 3060 laptop GPU; a run takes 30-60 min. The tabular models take 1-10 min per target (XGBoost on the GPU if available); evaluation runs on 8 CPU processes.

</details>

## Repository structure

<details>
<summary>Show the layout</summary>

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
docs/                   analysis plans and results write-ups
data/                   raw and processed data (not in git)
results/                models, predictions, tables and figures (not in git)
```

</details>

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests use small synthetic series and do not need the CITY data. They check the segmenting and windowing (no window crosses a gap or participant), the labels, the participant split, the features (no look-ahead), the metrics against scikit-learn, the alarm replay, and that the BiLSTM is standardised with training participants only. GitHub Actions runs them on Python 3.11 and 3.13 on every push and pull request.

## Citation

If you use this code, please cite it (GitHub also shows this under **Cite this repository**, from [CITATION.cff](CITATION.cff)):

```bibtex
@software{kwak2026cgmhypo,
  author  = {Kwak, Michal},
  title   = {cgmhypo: hypoglycaemia prediction from CGM data, random forest vs. BiLSTM on the CITY trial},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/michalkwak/hypoglycemia-prediction},
  license = {MIT}
}
```

## License

Released under the [MIT licence](LICENSE).
