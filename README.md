# Hypoglycaemia prediction from CGM data

Code for the bachelor's thesis *Hypoglycemia Prediction from Continuous Glucose Monitoring Data: A Comparative Analysis of Deep Learning and Tree-Based Ensemble Approaches* (University of Helsinki, 2026).

Two experiments on the CITY trial data (153 adolescents and young adults with type 1 diabetes, Dexcom G5):

1. **Replication** of the bidirectional LSTM of Shao et al. (JMIR Med Inform 2024;12:e56909), compared with the paper's results.
2. **Comparison** of Dave et al.'s random forest (J Diabetes Sci Technol 2021;15(4):842-855) with the BiLSTM on identical prediction times, labels and participants, including an alarm simulation.

## Layout

```
src/cgmhypo/            the package
  city.py               loading and cleaning the CITY tables
  series.py             segments, prediction times, labels, participant split, episodes
  features.py           Dave et al.'s features
  bilstm.py             Shao et al.'s BiLSTM, GPU window batching, training loop
  forest.py             Dave et al.'s random forest
  metrics.py            AUC (DeLong), AP, operating points, participant bootstrap
  alarms.py             replaying scores as a real-time alarm
  published.py          numbers copied from the papers
  replication/          experiment 1: data, evaluation tables, figures
  comparison/           experiment 2: data, training, evaluation, alarm simulation, figures
scripts/                command-line entry points that train, evaluate and write results
notebooks/              report notebooks that display the results
  archive/              earlier exploration (OhioT1DM LSTM, Manchester features and random forest)
data/                   raw and processed data (not in git)
results/                models, predictions, tables and figures (not in git)
```

## Setup

```
pip install -e .
```

Install the PyTorch build that matches your GPU first (see pytorch.org); `pip install -e .` does not replace an existing torch.

## Data

The CITY data are publicly available from the Jaeb Center for Health Research (study "CITY": *A Randomized Clinical Trial to Assess the Efficacy and Safety of Continuous Glucose Monitoring in Young Adults 14-<25 with Type 1 Diabetes*). Put the release's `Data Tables` folder at `data/CITY/Data Tables/`. Other locations can be set with the `CGM_DATA_DIR` and `CGM_RESULTS_DIR` environment variables.

The source of the data is the CITY Study Group, but the analyses, content and conclusions presented herein are solely the responsibility of the authors and have not been reviewed or approved by the CITY Study Group.

## Running

```
python scripts/replicate_shao.py      # experiment 1 -> results/shao_replication/
python scripts/compare_models.py      # experiment 2 -> results/comparison/
```

Both scripts skip models whose predictions already exist and resume interrupted BiLSTM runs from their last epoch. `--smoke` runs a quick end-to-end check on a few participants. `--help` lists the other options.

One BiLSTM epoch takes about 3.5 min on an RTX 3060 laptop GPU; a run takes 30-60 min. The random forests and all evaluation run on the CPU in minutes.
