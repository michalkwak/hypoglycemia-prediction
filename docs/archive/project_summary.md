# Project summary: hypoglycaemia prediction on CITY

Status as of 18 October 2026. Branch `comparison`. All numbers below come from `results/`. Unless stated otherwise, they are from the single 107/23/23 participant split, on the 23 test participants, with participant-bootstrap 95 % CIs.

---

## 1. The project in one paragraph

The thesis reviews three studies that predict hypoglycaemia from CGM data with different model families:
- Dave et al. 2021, random forest;
- Duckworth et al. 2024, XGBoost;
- Shao et al. 2024, BiLSTM.

The review's central problem is that their numbers cannot be directly compared. They differ in data, sensor, label definition, split and metrics, so the literature review can only compare the general approach.

The experiment removes that problem. It re-implements Dave's Random Forest, Shao's BiLSTM, Duckworth's XGBoost and logistic regression. **All of them run on one public data set (CITY), the same prediction times, the same labels and the same held-out participants**.

Core questions:
- whether the model family matters for discrimination and for alarm fatigue
- how the models compare with what CGM devices already do
- how much the evaluation choices themselves affect the results

**Short answer:** under identical conditions, all learned models perform almost the same (AUC within about 0.3 points). Evaluation choices change the numbers far more than the model choice. At the alarm level, learned models need about half the false alarms of a device-style "low soon" rule to give the same early warning.

---

## 2. Status

| Part | State | Where |
|---|---|---|
| Shao BiLSTM replication | done | `results/shao_replication_seed42/`, `notebooks/shao_replication.ipynb` |
| Dave RF vs. Shao BiLSTM, 6 targets (thesis comparison) | done | `results/comparison_seed42/`, `notebooks/model_comparison.ipynb` |
| Model grid (3 input representations x 4 model families) and 2 references | done (3 targets) | same |
| Night-time and severe (< 54 mg/dL) subgroups, calibration | done | same |
| Alarm simulation with CIs; early-warning thresholds (>= 15 min ahead) | done | same |
| 5-fold participant cross-validation | implemented and smoke-tested, **not run yet** | `scripts/cross_validate.py`, `notebooks/cross_validation.ipynb` |
| External validation (OhioT1DM, Manchester) | not started | data already in `data/` |
| Hyperparameter tuning with an equal budget per family | not started | - |

---

## 3. What is compared

### 3.1 Two experiments

**Experiment 1: replication of Shao et al.** The BiLSTM is reproduced with Shao's approach:
- The target is the class of the single reading exactly 30 min ahead.
- The input is 72 readings ending 30 min before the target, plus sex, age and HbA1c.
- Classes: mild hypoglycaemia is 54-70 mg/dL (including 70), severe is below 54.
- Training uses RMSprop with batch size 64, early stopping on development accuracy, and Keras defaults.

The results are compared with the paper's Tables 1 and 2.

**Experiment 2: comparison on identical rows.** One set of prediction times, one participant split and one label definition, used by every model:

| Input representation (all end at the prediction time *t*) | Logistic regression | Random forest | XGBoost | BiLSTM |
|---|---|---|---|---|
| Dave's 9 VIP features (4 h of CGM, hour, day of week) | yes | yes (Dave's model) | yes | - |
| Dave's features + sex, age, HbA1c | yes | yes | yes | - |
| Raw 6 h of readings (72) + sex, age, HbA1c (Shao's input) | yes | yes (Shao's RF set-up) | yes | yes (Shao's model) |

Two reference models with no training required:
- **Last reading:** the current glucose value
- **Slope extrapolation:** glucose extrapolated along its 15-min slope (the approach current CGM sensors mainly use)

The thesis comparison is Dave's RF vs Shao's BiLSTM on six targets. The rest of the grid is on three targets (`within_0_30`, `within_45_60` and `at_30`) and is the extension towards the paper.

### 3.2 Each comparison summary

- **BiLSTM vs. RF on Dave's features:** the two published approaches, head to head.
- **BiLSTM vs. RF on raw readings (same inputs):** the model family only. This is Shao's own comparison, in which the RF lost.
- **RF on Dave's features vs. RF on raw readings:** feature engineering only.
- **Features vs. features + context:** the value of sex, age and HbA1c.
- **Any model vs. last reading or slope:** what learning adds beyond the trivial signal and beyond what devices already do.

---

## 4. Conventions

### 4.1 Data
- **CITY trial** (Laffel et al., JAMA 2020): 153 adolescents and young adults (14-<25 years) with type 1 diabetes and HbA1c 7.5-<11 % at screening, wearing Dexcom G5 sensors. Public Jaeb Center release. Duckworth et al. used the same data.
- **Cleaning:**
  - 8,365,951 records; calibration records dropped (30,541).
  - Repeated timestamps dropped (171).
  - A reading less than 4 min after the previously kept one is a second upload of the same reading and is dropped (48,260). 61 participants were uploaded twice from devices whose clocks differ.
  - **8,286,979 readings kept.**
- Dexcom's LOW and HIGH codes are kept as 39 and 401 mg/dL. Glucose is in mg/dL throughout.
- **Segments:** a new segment starts after any interval longer than 7.5 min, that is, after any missing reading. No input or target window crosses a gap; nothing is interpolated.
- **Dates:** CITY shifts dates for anonymity. Clock times and the weekly cycle are preserved. Lows peak at 03:00-04:00 (about 4 % of readings, against about 2.2 % in the daytime). HbA1c tests almost never fall on two particular weekdays.

### 4.2 Prediction times and labels (experiment 2)
- **Prediction time *t*:** a reading with 71 earlier and 12 later readings in the same segment, that is, 6 h of history including *t* and 60 min of complete future. That gives **6,595,014 prediction times (22,899 patient-days)**. Every model and every target uses exactly these rows.
- **Hypoglycaemia:** a reading **below 70 mg/dL**. 70 itself counts as not low, matching thesis equations 2.3 and 2.4. Severe means below 54.
- **Targets** (one reading = 5 min):
  - `within_0_15`, `within_15_30`, `within_30_45`, `within_45_60`: any reading below 70 in that window (Dave's Table 3).
  - `within_0_30`: any reading below 70 in the next 30 min. This is **equation 2.3 with H = 6**, the primary target and the alarm target.
  - `at_30`: the reading exactly 30 min ahead is below 70. This is **equation 2.4**, Shao's definition and Dave's Table 4.
  - `severe_within_0_30` (evaluation only): a reading below 54 in the next 30 min, ranked with each model's below-70 score.
- **Views** (subsets of test prediction times):
  - `not_low` (**primary**): the current reading is at least 70 mg/dL. When glucose is already low, the device's own alarm is active and predicting "low soon" is trivial. Duckworth removed these times, and the thesis plan (Section 4.2) says the same.
  - `all`: every prediction time, as Dave and Shao report.
  - `night_not_low`: `not_low` between 23:00 and 06:00 (Dave's night).
- Models are **trained on all prediction times**, as Dave and Shao did; only evaluation is restricted.

### 4.3 Split
- **Participants are split 70/15/15** into training, development and test sets (seed 42), giving **107/23/23**. All numbers in this summary come from this exploratory split. The thesis experiment uses the same seed and split (`python scripts/compare_models.py --thesis`, results in `results/comparison_seed42/`). No participant appears in two sets.
- The **development set** is used for BiLSTM early stopping, XGBoost early stopping and every threshold. The test set is never used for any choice, except the Youden comparison with Dave (see 4.5).
- Test prevalence (`within_0_30`) is 0.94 % (`not_low`) and 2.24 % (`all`). The test set has fewer lows than training (0.42 vs. 0.72 episodes per patient-day). This is one reason cross-validation is needed.

### 4.4 Models and training (all settings fixed in advance; nothing tuned on test results)
- **Random forest** (Dave):
  - 300 trees, floor(sqrt(p)) features per split (R's default, 3 for Dave's 9 features);
  - at least 20 rows per leaf, 500,000 bootstrap rows per tree;
  - binary target (below 70).
  - Dave's insulin and carbohydrate variant is impossible, because CITY has no pump data.
- **XGBoost:**
  - depth 6, learning rate 0.05, 80 % row and column subsampling;
  - up to 2,000 rounds, with early stopping on development log loss.
  - These are common defaults; Duckworth tuned with Optuna.
- **Logistic regression:** standardised inputs, L2 penalty with C = 1, no class weights.
- **BiLSTM** (Shao):
  - Architecture: one bidirectional LSTM layer with 128 units per direction; the final states are concatenated with sex, age and HbA1c and fed to a dense 3-class softmax (not low, 54-69 mg/dL, below 54). The risk score is P(54-69) + P(< 54).
  - Training uses the **stabilised approach**: RMSprop at learning rate 1e-3 and batch size 64 (as in Shao), plus gradient clipping at 1.0, the learning rate multiplied by 0.3 after each epoch without improvement (down to 1e-5), and early stopping on development loss with patience 4.
  - **Why the approach deviates from Shao's:** with Shao's own settings, training on CITY diverged. Training loss rose from 0.067 to 0.141 after about 12 epochs. One CITY epoch has about 74,000 updates, against about 1,600 in Shao's data.
  - The approach was fixed before any comparison result was seen.
- **One model per target** for every family, as in Dave.

### 4.5 Metrics
- **Prevalence** is always reported next to precision and AP, because both depend on it.
- **AUC:** a DeLong CI (as in Shao) and a **participant-bootstrap CI**, from 1,000 resamples of the test participants. DeLong treats correlated 5-min readings as independent and is too narrow, so the bootstrap is the one to quote.
- **Average precision (AP):** the area under the precision-recall curve, with a bootstrap CI.
- **Operating points:** the threshold is set on the development participants for 80/90/95 % sensitivity and applied unchanged to the test participants. At each point: sensitivity, specificity, precision, and false positives per patient-day. The last counts every 5-min prediction, so it is not the number of alarms a patient hears.
- **Youden threshold on the test set:** used only to mimic Dave's procedure when comparing with their published numbers.
- **Paired differences:** model A minus model B on the same bootstrap resamples. A CI that excludes 0 means the difference is beyond what resampling participants explains.
- **Calibration:**
  - the Brier score, and the Brier skill score against always predicting the prevalence;
  - the calibration intercept and slope (ideal 0 and 1).

### 4.6 Alarm simulation (target `within_0_30`)
- **When an alarm can fire:** only while the current reading is at least 70 mg/dL.
- **Rules:**
  - `every_reading`: every prediction above the threshold is an alarm;
  - `snooze_30`: no new alarm for 30 min after one;
  - `2_in_a_row_snooze_30` and `3_in_a_row_snooze_30`: the threshold must be crossed on 2 or 3 consecutive readings, with the same snooze.
- **Episode:** a reading below 70 with no reading below 70 in the previous 30 min, so dips less than 30 min apart form one episode (Gadaleta et al.). Only episodes whose six preceding readings are prediction times are scored. The test set has 1,231 episodes.
- **Detection:**
  - **Detected** means an alarm fired 5-30 min before onset.
  - **Detected at least 15 min ahead** means an alarm fired 15-30 min before onset.
  - The lead time is measured from the first such alarm.
- **True and false alarms:**
  - An alarm is **true** if a reading below 70 follows within 30 min; otherwise it is **false**.
  - A false alarm is a **near miss** if glucose fell to 80 or lower within 30 min, or below 70 within 30-60 min.
- **Thresholds:**
  - *Standard:* the highest threshold that detects at least 90 % of development episodes 5-30 min ahead.
  - *Early warning:* the highest threshold that detects 50/70/90 % of development episodes at least 15 min ahead, under `every_reading`.
  - Under any 30-min snooze, about 67 % early detection is the ceiling for every model, so snooze rules cannot reach 70 % or 90 %. This is documented in `alarm_simulation.py`.
- **CIs:** participant bootstrap, with the same resamples for every model, so differences are paired.

---

## 5. Results

### 5.1 Replication of Shao et al.
| | AUC mild (54-70) | AUC severe (< 54) |
|---|---|---|
| Shao, primary test set (China, mostly T2D) | 97.22 | 99.64 |
| Shao, US validation, T1D subgroup | 93.49 | 95.89 |
| **This study, CITY test set** (bootstrap CI) | **98.11** (97.66-98.46) | **99.11** (98.47-99.48) |
| Last input reading alone | - | 98.65 (97.87-99.11) |

- **AUC:** the replication reaches Shao's level and above. But the last reading alone gets almost as far: the BiLSTM adds +0.47 AUC points for severe and +0.64 for below 70.
- **Specificity at fixed sensitivity:**
  - at 90 % sensitivity (mild): 95.95 %, against Shao's 88.43 %;
  - at 95 % sensitivity (severe): 97.32 %, against Shao's 87.34 %.
- **Precision:** below-70 precision at 90 % sensitivity is about 33 % in the `all` view and about 15 % in `not_low`. Most alarms would be false.
- **Training:** Shao's recipe diverged on CITY (see 4.4). The best epoch was 11 of 21.

### 5.2 Thesis comparison: Dave's RF vs. Shao's BiLSTM (`not_low`)
| Target | Prevalence | BiLSTM AUC / AP | RF AUC / AP | Last reading AUC / AP |
|---|---|---|---|---|
| within 0-30 min | 0.94 % | 98.75 / 51.5 | 98.71 / 51.4 | 97.46 / 30.2 |
| within 45-60 min | 1.23 % | 94.56 / 18.4 | 95.39 / 22.5 | 91.52 / 12.4 |
| exactly at 30 min | 0.71 % | 98.33 / 30.2 | 98.40 / 33.7 | 96.84 / 17.6 |

Paired differences (BiLSTM - RF):
- **0-30 min:** AUC +0.04 (-0.07 to 0.13), AP +0.16 (-0.97 to 1.26). No difference.
- **45-60 min:** AUC -0.82 (-1.10 to -0.55), AP -4.07 (-5.88 to -2.43). **The RF is better.**
- **At 30 min:** AP -3.49 (-4.98 to -2.10). The RF is better.

At 90 % sensitivity (0-30 min), both have precision of about 23 % and about 8 false positives per patient-day (5-min predictions).

### 5.3 The model grid (`within_0_30`, `not_low`)
| | Dave features | + context | Raw 6 h + context |
|---|---|---|---|
| Logistic regression | 98.49 / 45.9 | 98.49 / 46.0 | 98.50 / 47.0 |
| Random forest | 98.71 / 51.4 | 98.60 / 50.1 | 98.48 / 46.5 |
| XGBoost | 98.82 / 51.0 | 98.80 / 50.4 | 98.79 / 52.6 |
| BiLSTM | - | - | 98.75 / 51.5 |
| Slope extrapolation | 98.13 / 29.0 | | |
| Last reading | 97.46 / 30.2 | | |

(Each cell is AUC / AP, in %.)

- **Shao's comparison, BiLSTM vs. RF on the same raw inputs:** the BiLSTM wins by +0.27 AUC (0.13-0.44) and +5.0 AP (3.5-6.5) at 0-30 min, but not at 45-60 min. Shao reported gaps of about 2-3 AUC points on their data.
- **Feature engineering helps the RF:** Dave's features beat raw inputs by +0.23 AUC and +4.8 AP.
- **XGBoost needs no feature engineering:** on raw readings it matches the BiLSTM (AP 52.6).
- **Context factors don't help:** sex, age and HbA1c add nothing and slightly hurt the RF (-1.2 AP).
- **What drives the predictions:**
  - In the RF, the current glucose accounts for 58-91 % of the impurity decrease. Hour of day matters only at longer horizons (7 % at 45-60 min).
  - Dave's importance plot ranked hour first. In XGBoost, current glucose is 86 % of the gain.
- **Subgroups:**
  - Night-time results match daytime results.
  - For severe lows (prevalence 0.10 %), the BiLSTM has the best AP: 15.7, against 11.2 for the RF. It is the only model trained with a below-54 class.
- **Calibration:** the BiLSTM and tree models are well calibrated (calibration slope 1.0-1.3, intercept close to 0).

### 5.4 Evaluation choices move the numbers more than models do (same rows, same models)
- **Label definition:** "within 30 min" vs. "exactly at 30 min" changes the BiLSTM's AP from 51.5 to 30.2.
- **Already-low times:** including them (`all` instead of `not_low`) raises the BiLSTM's AP from 51.5 to 87.6.
- **Dave's published numbers:** sensitivity and specificity of about 91-96 % and 90-97 % are reproduced or exceeded on CITY in the `all` view with Dave's test-set Youden threshold. For example, within 0-15 min gives 99.2 / 97.6. These easy cases are what make such numbers look high.

### 5.5 Alarms
**Standard criterion** (90 % of development episodes detected 5-30 min ahead, `snooze_30`):

| Model | False alarms per patient-day |
|---|---|
| RF | 0.17 (0.14-0.22) |
| BiLSTM | 0.21 (0.16-0.27) |
| Last reading | 0.57 |
| Slope extrapolation | 1.10 |

But the median warning comes only **10 min** ahead, and only 18-26 % of episodes get an alarm at least 15 min ahead.

**Early-warning criterion** (`every_reading`; false alarms per patient-day at a given share of development episodes detected at least 15 min ahead):

| Model | 50 % | 70 % | 90 % |
|---|---|---|---|
| BiLSTM | 0.69 | 1.29 | 2.98 |
| XGBoost (Dave features) | 0.85 | 1.45 | 3.42 |
| RF (Dave features) | 0.84 | 1.49 | 3.54 |
| RF (raw readings) | 1.14 | 2.18 | 5.61 |
| Slope extrapolation | 1.83 | 3.15 | 5.82 |
| Last reading | 3.72 | 6.22 | 13.13 |

Paired differences at 70 %:
- RF - BiLSTM: +0.20 (0.13-0.28) false alarms per day;
- RF - slope extrapolation: -1.67 (-2.21 to -1.26);
- RF on Dave features - RF on raw readings: -0.70 (-0.87 to -0.55).

**What this shows:**
- Learned models need about half the false alarms of a device-style rule for the same early warning.
- The BiLSTM's only clear advantage shows up here, and it is small.
- A fixed 30-min snooze caps early warning at about 67 % for any model.

---

## 6. What is novel

Ranked by how solid the finding is right now:

1. **A controlled head-to-head of the published approaches.** The reviewed studies can't be compared (thesis Sections 2.2 and 6.3). This is the first comparison of Dave's RF and Shao's BiLSTM, with XGBoost and logistic regression added, on the same public data, rows, labels and held-out participants. *Finding:* model family barely matters for discrimination (AUC within about 0.3 points at 30 min). An engineered-feature RF or XGBoost matches the BiLSTM, and the RF is better further ahead.
2. **Evaluation choices dominate.** Label definition, the inclusion of already-low times and the alarm-detection criterion change the results by 20-36 AP points. Model choice changes them by 0-5. This puts numbers on the thesis's argument that published results can't be compared.
3. **The alarm-level view changes the story.**
   - High AUC (about 98-99) coexists with precision of about 23 % and alarms only about 10 min ahead.
   - When early warning is required, learned models halve false alarms compared with device-style slope extrapolation.
   - A fixed snooze makes high early-warning rates impossible.
4. **Shao's result, re-examined.**
   - The BiLSTM's advantage over a raw-input forest is real but small (+0.27 AUC). It disappears with feature engineering or gradient boosting.
   - Shao's training recipe is unstable at this data size.
   - The 6-h history and context add little beyond the last reading (+0.5 AUC).

*Caveat for all of them:* one split and 23 test participants, until cross-validation and external validation are done.

---

## 7. How to use this in the thesis

### 7.1 What to change in the current draft
- **Section 4.2 (Experimental section).** Replace the Manchester plan:
  - **Data:** CITY (153 participants, public, Dexcom G5, the same data as Duckworth). Manchester is small (17 participants, some with missing data; thesis Section 6.3) and is kept for external validation.
  - **Models:** Dave's RF (9 VIP features) and Shao's BiLSTM; optionally mention the extended grid.
  - **Labels:** below 70 mg/dL within 30 min (eq. 2.3), the four Dave windows, and exactly 30 min (eq. 2.4). Times already below 70 are excluded from evaluation, not from training. This differs from the plan, so state it.
  - **Validation:** a participant-level 70/15/15 split with participant-bootstrap CIs, not leave-one-patient-out. (LOPO with a BiLSTM would need 153 trainings.) Add cross-validation if it finishes before the deadline.
  - **Metrics:** as planned (sensitivity, specificity, precision, AUROC, AP), plus false alarms per patient-day and an alarm simulation.
- **Chapter 5 (Experiments and results).** Suggested order (about 4-6 pages):
  1. Set-up (one table: data, prediction times, split, prevalence).
  2. Replication of Shao (the table in 5.1 and one paragraph on training instability).
  3. Head-to-head on identical rows (the table in 5.2 and the paired differences).
  4. Evaluation choices (label definition and `not_low` vs. `all`; one small table).
  5. Alarms (the early-warning table or `results/comparison_seed42/alarm_early_detection.png`).
- **Discussion (Chapter 7):** answer the research questions with the findings in Section 6.
  - *Task definition:* 5.4.
  - *Detection vs. false alarms:* 5.2 and 5.5.
  - *Generalisation to new patients:* participant-level split, the Dave comparison and the caveats.
  - *Alarm fatigue:* 5.5.
  - *Model decisions:* current glucose dominates, hour matters only further ahead, and Dave's ranking differs.
- **Abstract:** add one sentence on the experiment and its main finding.
- **"Use of AI in the Thesis":** it currently says "No AI has been used so far". This is no longer true. Describe how an AI assistant was used for the code, then check the university's guidance on what to disclose.

### 7.2 How to phrase the main finding (without overclaiming)
> On a public cohort of 153 young people with type 1 diabetes, the random forest of Dave et al. and the BiLSTM of Shao et al. reached almost identical discrimination when trained and tested on the same data, labels and held-out participants (AUROC 98.7 vs. 98.8 for hypoglycaemia within 30 min). The random forest was better at 45-60 min. Differences caused by evaluation choices (label definition, inclusion of times already in hypoglycaemia) were several times larger than differences between models. In a simulated real-time alarm, both models needed about half the false alarms of a glucose-trend rule for the same early warning, but most alarms came only 10-15 min ahead.

Say "on this data set", "single split" and "23 test participants". Don't say "deep learning is not better in general".

### 7.3 Limitations paragraph (thesis)
- One cohort (adolescents and young adults, poor control, Dexcom G5).
- One split with 23 test participants (cross-validation pending).
- No insulin or carbohydrate data.
- No hyperparameter tuning for any model; the BiLSTM uses a modified training recipe.
- Offline simulation with a prediction every 5 min.
- CITY dates are shifted, although clock times are preserved.

### 7.4 Figures that already exist
- `results/comparison_seed42/model_grid_within_0_30.png`: all models, AUC and AP with CIs.
- `results/comparison_seed42/alarm_early_detection.png`: early warning vs. false alarms.
- `results/comparison_seed42/windows_auc_ap.png`: Dave's windows, both models.
- `results/shao_replication_seed42/roc_test.png`, `training_curves.png`: the replication.

---

## 8. Path to a publication (JDST)

The **order** follows the value each step gives for its cost.
1. **Run the 5-fold cross-validation** (implemented): about 3 h of CPU and about 10 h of GPU. Without it, every claim rests on 23 test participants.
2. **External validation.** Train on CITY and test unchanged on OhioT1DM (Medtronic, 12 people) and the Manchester participants with 5-min data. This needs:
   - loaders for both data sets;
   - glucose-only versions of every model (no sex, age or HbA1c there; Dave's features without context already qualify, and the BiLSTM needs a glucose-only variant);
   - unit handling (mmol/L for Manchester).

   Shao's paper is about generalisation, so reviewers will expect this.
3. **A realistic device baseline.** `DeviceCGMAlerts.txt` holds each participant's configured alert settings (Low threshold of 55-80 mg/dL, Urgent Low, and Urgent Low Soon on some devices). Simulating each participant's own configured alert gives the comparison clinicians care about.
4. **Equal-budget tuning.** A small search on the development participants with the same budget per family, for example 20 trials: learning rate, hidden size and batch size for the BiLSTM; depth and learning rate for XGBoost; leaf size for the RF. This answers the reviewer objection "you didn't tune X". A larger BiLSTM batch with mixed precision is about 4.5x faster per epoch.
5. **Pre-specified primary endpoints**, stated in the paper:
   - AP for `within_0_30`, `not_low`;
   - false alarms per patient-day at 70 % early detection under `every_reading`.

   Everything else is secondary.
6. **Reporting:**
   - the TRIPOD+AI checklist, including calibration (done) and subgroups (done);
   - the code on GitHub with an environment file;
   - data access instructions and the Jaeb data acknowledgement (check the exact wording in the CITY data-use terms).
7. **Literature:** add the prior work the reviewed papers themselves cite, such as Mosquera-Lopez et al. (recurrent network, big data set; cited by Dave and Shao) and Kodama et al. 2021 (meta-analysis; cited by Duckworth). Position the paper as "controlled comparison + evaluation choices + alarm-level evaluation".
8. **Rewrite** in JDST's original-article format (check the current author guidelines for length, abstract structure and figure limits), with the supervisors as co-authors.

---

## 9. Reproducing everything

```
pip install -e .                                   # once; install the CUDA build of torch first
python scripts/replicate_shao.py                   # experiment 1   -> results/shao_replication_seed42/
python scripts/compare_models.py                   # experiment 2   -> results/comparison_seed42/
python scripts/cross_validate.py --models bilstm --train-only    # cross-validation, GPU part
python scripts/cross_validate.py --models tabular --train-only   # cross-validation, CPU part (can run in parallel)
python scripts/cross_validate.py --models                        # evaluate        -> results/cross_validation_seed42/
```

- **Skipping and resuming:** every script skips models whose predictions exist, and BiLSTM runs resume from their last epoch.
- **Re-scoring:** delete a model's folder to retrain it, and delete `evaluation/` to re-score.
- **Smoke test:** `--smoke` runs a quick end-to-end check.
- **Code layout:** see `README.md`. Every convention above is also written in the docstrings of `src/cgmhypo/` (`city.py`, `series.py`, `features.py`, `tabular.py`, `bilstm.py`, `alarms.py`, `comparison/*.py`, `replication/*.py`).
- **Key result files** in `results/comparison_seed42/`:
  - `results_not_low.csv` and `results_all.csv` (thesis comparison);
  - `paired_differences_not_low.csv`;
  - `model_grid_*.csv`;
  - `results_night_not_low.csv`, `results_severe_not_low.csv` and `calibration.csv`;
  - `alarm_summary.csv` and `alarm_early_summary.csv`;
  - `alarm_paired_differences.csv` and `alarm_early_paired_differences.csv`;
  - `comparison_with_dave.csv` and `label_definitions_not_low.csv`.

---

## 10. Glossary

| Term | Meaning |
|---|---|
| AUC / AUROC | Probability that a random positive gets a higher score than a random negative; insensitive to prevalence |
| AP | Average precision, the area under the precision-recall curve; depends on prevalence |
| Prediction time *t* | The moment a prediction is made; inputs end at *t* |
| `not_low` | Prediction times where glucose at *t* is at least 70 mg/dL |
| Episode | A reading below 70 with no reading below 70 in the previous 30 min |
| Early detection | An alarm 15-30 min before an episode's onset |
| Participant bootstrap | Resampling whole participants with replacement, so correlated readings stay together |
| Paired difference | Difference between two models on the same resamples |
| Development set | Participants used for early stopping and thresholds, never for reporting |
| Stabilised recipe | Shao's training plus gradient clipping, learning-rate reduction and early stopping on loss |
