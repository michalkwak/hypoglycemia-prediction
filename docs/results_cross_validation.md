# Results: 5-fold participant-level cross-validation (round 1, untuned)

Run on 8 December 2026 with seed 42 (`python scripts/cross_validate.py`). The tables are in `results/cross_validation_seed42/`. The methods, endpoints, margins and decision rule are set out in `docs/analysis_plan_paper.md`, Sections 4 to 9.

## Summary

- **The primary comparisons reach the decisions predicted in advance.**
  - On average precision (E1), the BiLSTM is equivalent to both the random forest and XGBoost on Dave's features.
  - On false alarms (E2), the BiLSTM differs from both by less than the margin.
  - The random forest gives about 2 fewer false alarms per patient-day than slope extrapolation.
- **Model family matters less than the inputs and the target.**
  - All learned models on Dave's features or raw readings lie within 0.7 AUC points of each other at 0-30 min (97.57 to 98.19).
  - The ranking changes with the prediction horizon: the tree models beat the BiLSTM at 45-60 min.
- **Every finding of the single-split exploration (October 2026) reproduces** in direction and size, with intervals 2 to 3 times narrower.
- **Two of the five primary decisions are fragile:**
  - BiLSTM vs. random forest on E2 is "different" when the margin is halved.
  - BiLSTM vs. XGBoost on E2 becomes "equivalent" under the Bonferroni-adjusted 99 % interval.

## Design

- **Data:** CITY, 153 participants. Each fold has 30 or 31 test participants and 23 development participants; the rest train (99 or 100).
- **Prediction times:** 6.6 million in total, 1.08 to 1.50 million per fold.
- **Predictions:** every participant's predictions come from the fold model that did not see them. The test-fold predictions are pooled across folds.
- **Confidence intervals:** from a participant bootstrap (1,000 resamples of all 153 participants). Comparisons are paired, first model minus second.
- **Primary view:** `not_low` (current reading at least 70 mg/dL). Primary target: `within_0_30` (any reading below 70 in the next 30 min).
- **Positives:** 1.58 % of `not_low` prediction times are positive for `within_0_30`. The fold range is 1.49 to 1.64 %.
- **Model settings:** fixed settings for every model (round 1). The BiLSTM uses the stabilised recipe: gradient clipping, learning-rate reduction, and early stopping on development loss.

## Primary endpoints

- **E1:** average precision (AP, in percentage points) for `within_0_30`, `not_low` view. Margin: 3 points.
- **E2:** false alarms per patient-day when 70 % of episodes are detected at least 15 min ahead. The alarm fires on every reading, with thresholds set on each fold's development participants. Margin: 0.25.

| | Comparison | Endpoint | Difference | 95 % CI | Decision (95 %) | Decision (99 %) | Half margin | Double margin |
|---|---|---|---|---|---|---|---|---|
| C1 | BiLSTM − random forest (Dave) | E1 | +0.07 | −0.42 to 0.54 | equivalent | equivalent | equivalent | equivalent |
| C1 | BiLSTM − random forest (Dave) | E2 | −0.22 | −0.27 to −0.16 | small difference | small difference | **different** | small difference |
| C2 | BiLSTM − XGBoost (Dave features) | E1 | −0.13 | −0.59 to 0.33 | equivalent | equivalent | equivalent | equivalent |
| C2 | BiLSTM − XGBoost (Dave features) | E2 | −0.07 | −0.13 to −0.01 | small difference | **equivalent** | small difference | small difference |
| C3 | Random forest (Dave) − slope extrapolation | E2 | −2.11 | −2.32 to −1.87 | different | different | different | different |

Notes on the primary endpoints:

- **The plan's expectations (Section 8) were all met:**
  - C1 and C2 on E1: equivalent.
  - C1 on E2: at most a small difference.
  - C3 on E2: a clear difference in favour of the learned model.
- **C1 on E2 is close to the margin.** The estimate (0.22 fewer false alarms per day for the BiLSTM, about one fewer every 4 to 5 days) lies inside the margin, but the 95 % interval reaches −0.27. It should be reported as a small advantage for the BiLSTM, not as equivalence.
- **C2 on E2 is fragile** in the plan's sense (Section 7): the decision changes under the 99 % interval.

## Discrimination, all models (`not_low` view)

AUC and AP in percentage points, with 95 % CIs. LR stands for logistic regression.

| Model | 0-30 min AUC | 0-30 min AP | 45-60 min AUC | 45-60 min AP | at 30 min AUC | at 30 min AP |
|---|---|---|---|---|---|---|
| BiLSTM (Shao) | 98.01 (97.80-98.22) | 53.43 (51.77-54.99) | 92.39 (91.68-93.13) | 20.23 (18.00-22.46) | 97.42 (97.12-97.72) | 32.41 (29.96-34.74) |
| Random forest, Dave features | 98.03 (97.84-98.23) | 53.36 (51.68-54.90) | 93.31 (92.72-93.96) | 25.40 (23.39-27.50) | 97.55 (97.30-97.80) | 35.71 (33.48-37.97) |
| Random forest, Dave features + context | 97.85 | 52.14 | 93.14 | 25.03 | 97.39 | 34.86 |
| Random forest, raw 6 h + context | 97.57 | 47.82 | 92.50 | 21.99 | 97.08 | 31.70 |
| XGBoost, Dave features | 98.19 (97.99-98.39) | 53.56 (51.88-55.08) | 93.55 (92.95-94.20) | 25.30 (23.30-27.41) | 97.72 (97.48-97.97) | 35.47 (33.28-37.64) |
| XGBoost, Dave features + context | 98.17 | 53.14 | 93.46 | 25.03 | 97.70 | 35.22 |
| XGBoost, raw 6 h + context | 98.17 | 54.73 | 93.02 | 22.87 | 97.64 | 34.62 |
| LR, Dave features | 97.69 | 48.71 | 91.55 | 19.63 | 96.93 | 29.81 |
| LR, Dave features + context | 97.68 | 48.60 | 91.50 | 19.51 | 96.91 | 29.66 |
| LR, raw 6 h + context | 97.70 | 49.54 | 91.49 | 18.83 | 97.06 | 29.37 |
| Slope extrapolation | 97.28 | 32.79 | 89.99 | 14.92 | 96.41 | 22.61 |
| Last reading | 96.14 | 32.77 | 88.46 | 15.05 | 95.30 | 20.34 |

Positives (`not_low`): 1.58 % at 0-30 min, 2.07 % at 45-60 min and 1.22 % at 30 min. Every CI is in `results_not_low.csv`.

### Secondary comparisons (paired, `not_low` view)

| Question | Comparison | 0-30 min | 45-60 min | at 30 min |
|---|---|---|---|---|
| Model family on the published inputs | BiLSTM − random forest (Dave), AP | +0.07 (−0.42 to 0.54) | −5.17 (−6.35 to −4.03) | −3.30 (−4.22 to −2.52) |
| | BiLSTM − random forest (Dave), AUC | −0.02 (−0.07 to 0.02) | −0.93 (−1.14 to −0.71) | −0.12 (−0.22 to −0.05) |
| Model family on identical inputs (Shao's comparison) | BiLSTM − random forest on raw 6 h + context, AP | +5.60 (4.88 to 6.23) | −1.76 (−2.56 to −0.97) | +0.71 (−0.21 to 1.50) |
| Feature engineering | Random forest: Dave features − raw 6 h + context, AP | +5.53 (5.17 to 5.88) | +3.41 (2.64 to 4.23) | +4.01 (3.43 to 4.63) |
| Context factors (sex, age, HbA1c) | Random forest: with − without context, AP | −1.22 (−1.41 to −1.05) | −0.36 (−1.06 to 0.32) | −0.85 (−1.36 to −0.34) |
| Boosting vs. bagging | XGBoost − random forest, Dave features, AUC | +0.16 (0.13 to 0.18) | +0.24 (0.19 to 0.28) | +0.18 (0.15 to 0.21) |
| Learned model vs. trend rule | Random forest (Dave) − slope extrapolation, AP | +20.56 (19.70 to 21.52) | +10.48 (9.33 to 11.66) | +13.10 (12.02 to 14.19) |

What the comparisons show:

- **Shao et al.'s advantage of the BiLSTM over a random forest reproduces only partly.** It holds against a forest fed the same raw readings at 0-30 min. It disappears against a forest given Dave's engineered features, and it reverses at 45-60 min.
- **Engineered features help the random forest** by 3 to 6 AP points.
- **Sex, age and HbA1c do not help** any family; they slightly hurt the random forest.
- **XGBoost beats the random forest** by a small but consistent margin in AUC (0.2 points).

### Stability across folds

| Measure (0-30 min, `not_low`) | BiLSTM | Random forest (Dave) | XGBoost (Dave) |
|---|---|---|---|
| AUC per fold, mean (SD) | 98.04 (0.11) | 98.04 (0.14) | 98.20 (0.11) |
| AP per fold, mean (SD) | 53.99 (1.25) | 53.31 (1.08) | 53.52 (1.23) |

Per-fold patterns of BiLSTM − random forest (Dave):

- **0-30 min AP:** the BiLSTM is higher in 5 of 5 folds, by 0.34 to 1.30 points (mean +0.68).
- **45-60 min AUC and AP:** the BiLSTM is lower in 5 of 5 folds.
- **Severe lows (AP):** the BiLSTM is higher in 5 of 5 folds.

The pooled 0-30 min difference (+0.07) is smaller than the per-fold mean (+0.68). The BiLSTM's fold models are less consistently calibrated (see Calibration), so pooling their scores costs it about 0.6 AP points. Both numbers are well inside the 3-point margin.

### Subgroups and views (0-30 min)

| Model | Severe (<54 mg/dL) AUC | Severe AP | Night (23:00-06:00) AUC | Night AP | `all` view AUC | `all` view AP |
|---|---|---|---|---|---|---|
| BiLSTM (Shao) | 97.56 | 14.71 (13.19-16.07) | 98.34 | 55.46 | 99.08 | 87.99 |
| Random forest (Dave) | 97.64 | 10.92 (9.70-12.04) | 98.44 | 56.83 | 99.09 | 87.97 |
| XGBoost (Dave) | 97.85 | 12.11 (10.78-13.33) | 98.53 | 56.68 | 99.16 | 88.11 |
| Slope extrapolation | 97.24 | 9.31 | 97.68 | 33.90 | 98.28 | 61.58 |
| Last reading | 94.72 | 3.65 | 97.17 | 38.13 | 98.29 | 81.20 |

Positives: 0.21 % (severe), 1.55 % (night) and 3.76 % (`all`).

- **Severe lows:** the BiLSTM has the highest AP, 3.8 points above the random forest (3.15 to 4.45). Its three-class output was trained on the <54 class directly; the tabular models were trained on <70 only.
- **The `all` view:** including times when glucose is already low inflates AP from about 53 to 88, and lifts last reading from 33 to 81. This is the evaluation-choice effect the paper reports (research question 2).

## Alarms

Thresholds are set on each fold's development participants. False alarms are per patient-day, with 95 % CIs.

| Model | 50 % early detection | 70 % early detection | 90 % early detection | Alarm precision at 70 % (%) |
|---|---|---|---|---|
| BiLSTM (Shao) | 1.21 (1.09-1.35) | 2.24 (2.01-2.48) | 5.53 (4.98-6.11) | 52.3 |
| Random forest (Dave) | 1.35 (1.23-1.47) | 2.46 (2.23-2.68) | 6.05 (5.48-6.63) | 50.3 |
| XGBoost (Dave) | 1.30 (1.18-1.42) | 2.31 (2.10-2.52) | 5.83 (5.28-6.38) | 51.4 |
| LR (Dave) | 1.40 (1.27-1.53) | 2.69 (2.44-2.96) | 7.41 (6.64-8.22) | 48.2 |
| Random forest, raw 6 h + context | 2.04 (1.83-2.24) | 3.98 (3.60-4.38) | 9.82 (8.86-10.78) | 40.5 |
| Slope extrapolation | 2.72 (2.45-2.97) | 4.56 (4.14-4.94) | 9.57 (8.71-10.40) | 34.7 |
| Last reading | 5.72 (5.04-6.48) | 9.64 (8.53-10.85) | 20.46 (18.18-22.86) | 24.1 |

Early detection means an alarm 15 to 30 min before an episode starts.

- **Every learned model on Dave's features needs about half the false alarms of slope extrapolation**, a device-style trend rule, and a quarter of those of last reading.
- **The BiLSTM's advantage over the tree models is small:** 0.1 to 0.2 false alarms per day.

**Secondary rule, 30-minute snooze** (50 % detected at least 15 min ahead; no model reaches 70 % under a snooze):

| Model | False alarms per patient-day |
|---|---|
| BiLSTM | 0.62 (0.56-0.68) |
| Random forest (Dave) | 0.62 (0.57-0.68) |
| XGBoost (Dave) | 0.62 (0.56-0.68) |
| Slope extrapolation | 1.43 (1.31-1.54) |
| Last reading | 2.03 (1.80-2.27) |

Under the snooze rule, the BiLSTM and the random forest do not differ: +0.004 (−0.011 to 0.019).

## Calibration (0-30 min, `not_low`, pooled out-of-fold)

| Model | Brier skill score | Mean predicted (%) | Observed (%) | Intercept | Slope |
|---|---|---|---|---|---|
| BiLSTM (Shao) | 0.357 | 1.67 | 1.58 | −0.24 | 0.89 |
| Random forest (Dave) | 0.357 | 1.61 | 1.58 | 0.12 | 1.09 |
| XGBoost (Dave) | 0.359 | 1.59 | 1.58 | −0.02 | 0.99 |
| XGBoost, raw 6 h + context | 0.367 | 1.58 | 1.58 | 0.00 | 1.00 |
| LR (Dave) | 0.317 | 1.84 | 1.58 | −0.52 | 0.78 |

- **XGBoost is the best-calibrated family**, and the random forest is close.
- **The BiLSTM's fold models vary in calibration:** their intercepts range from −0.50 to +0.12, against 0.00 to 0.20 for the random forest. This is why pooling costs it a little AP.
- **Logistic regression overpredicts risk.**

## Comparison with the single-split exploration (October 2026)

| Finding | Exploration (23 test participants) | Cross-validation (153 participants) |
|---|---|---|
| BiLSTM − random forest, 0-30 min, AP | +0.16 (−0.97 to 1.26) | +0.07 (−0.42 to 0.54) |
| BiLSTM − random forest, 45-60 min, AUC / AP | −0.82 / −4.07 | −0.93 / −5.17 |
| BiLSTM − random forest, at 30 min, AP | −3.49 | −3.30 |
| BiLSTM − random forest, severe AP | +4.48 | +3.79 |
| BiLSTM − raw-input random forest, 0-30 min, AP | +4.98 | +5.60 |
| Random forest: Dave features − raw 6 h, 0-30 min, AP | +4.82 | +5.53 |
| Random forest: context − no context, 0-30 min, AP | −1.23 | −1.22 |
| False alarms/day at 70 %: BiLSTM / random forest / XGBoost / slope / last reading | 1.29 / 1.49 / 1.45 / 3.15 / 6.22 | 2.24 / 2.46 / 2.31 / 4.56 / 9.64 |
| 0-30 min AUC: BiLSTM / random forest | 98.75 / 98.71 | 98.01 / 98.03 |

- **Every difference between models reproduces** in direction and approximately in size.
- **The absolute numbers are lower in cross-validation** (AUC lower, false alarms per day higher) because the exploratory test participants had about half the cohort's rate of lows:
  - 0.42 vs. 0.70 episodes per patient-day.
  - 0.94 % vs. 1.58 % positives at 0-30 min.

  The ranking of models did not change. The cross-validated numbers should be the headline figures; single-split absolute numbers are optimistic for this cohort.

## Limitations of this run

- **Untuned:** every model uses fixed settings (round 1). Tuning is round 2 (plan Section 11).
- **One cohort:** CITY only, with adolescents and young adults on Dexcom G5. External validation (plan Section 10) is still to do.
- **Seen in advance:** the exploration results on one split of these data were seen before the plan was written (plan Section 8).
- **Pooling:** pooling scores across five fold models assumes the fold models are on a comparable scale. This holds for XGBoost and the random forest, and less well for the BiLSTM. Per-fold results are reported next to pooled ones.

## Files

| File in `results/cross_validation_seed42/` | Contents |
|---|---|
| `primary_endpoints.csv` | E1 and E2 decisions for C1 to C3 |
| `results_not_low.csv`, `results_all.csv`, `results_night_not_low.csv` | AUC, AP and operating points for every model, with CIs |
| `paired_differences_not_low.csv` | Paired bootstrap differences |
| `per_fold.csv`, `fold_paired_differences_not_low.csv` | Per-fold results and the number of folds favouring each model |
| `alarm_early_summary.csv`, `alarm_early_summary_snooze_30.csv` | Alarm results at 50/70/90 % early detection |
| `calibration.csv` | Brier skill score, calibration intercept and slope, pooled and per fold |
| `fold_summary.csv`, `folds.csv` | Fold sizes and participant assignment |
