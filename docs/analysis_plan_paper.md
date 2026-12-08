# Analysis plan: research paper

## 1. The paper in three sentences

Published studies of hypoglycaemia prediction use different model families, but they also differ in data, labels, splits and metrics, so their numbers cannot be compared. This paper compares the main model families on one public data set, under identical rules, and checks the result on other cohorts. It also shows how much evaluation choices change the numbers, and what the predictions mean as real-time alarms.

A paper is publishable when it adds something a reader cannot get elsewhere. Here, that is (1) a controlled comparison, (2) numbers for how much evaluation choices matter, and (3) an alarm-level view. The plan below keeps only what these three claims need.

## 2. Research questions

1. Does the model family matter when everything else is identical?
2. How much do evaluation choices change the results compared with model choice?
3. As a real-time alarm, how do learned models compare with a simple trend rule and with a CGM device's own alerts?
4. Do the findings hold on another cohort, of adults on insulin pumps with an older sensor generation?

## 3. Data

- **Development cohort, CITY:** 153 participants with type 1 diabetes, age 14 to under 25, Dexcom G5. I clean it as in the thesis plan.
- **External cohort, REPLACE-BG** (Aleppo et al., Diabetes Care 2017): 226 adults with type 1 diabetes on insulin pumps, age 19 to 78, Dexcom G4, about 6 months each. It replaces OhioT1DM and Manchester (Section 14, deviation 2). Loader: `src/cgmhypo/replace_bg.py`. Cleaning:
  - Same as CITY: drop calibration records, and drop readings less than 4 minutes after the previously kept one. Keep 39 and 401 mg/dL (LOW and HIGH).
  - Keep only readings uploaded from Dexcom receivers. 25 participants also uploaded their own Medtronic sensors, mostly at screening: 593,000 readings, 4 %.
  - Keep readings before enrolment and during the blinded run-in, as all CITY readings were kept.
  - Result: 14.2 million readings and 9.5 million prediction times. 2.40 % of `not_low` prediction times are positive for `within_0_30`, against 1.58 % in CITY.
- **No calendar dates in REPLACE-BG:** the release gives only days from enrolment and a clock time. Hour of day is known; day of week is not (Section 10).

## 4. Conventions (same as the thesis)

- Prediction time: 6 h of complete history and 60 min of complete future in the same gap-free segment.
- Hypoglycaemia: a reading below 70 mg/dL.
- Primary target: any reading below 70 in the next 30 minutes (`within_0_30`).
- Primary view: only times where the current reading is at least 70 (`not_low`).
- Secondary targets: `within_45_60` and `at_30`. Secondary views: `all` and `night_not_low` (23:00 to 06:00).
- Alarms: an alarm fires only while the current reading is at least 70. An episode is a first reading below 70 after 30 minutes without one. Early detection means an alarm 15 to 30 minutes before the episode starts.

## 5. Models

- **Round 1, fixed settings:** logistic regression, random forest and XGBoost on three input sets (Dave's features; the same plus sex, age and HbA1c; raw 6 h plus sex, age and HbA1c), the BiLSTM, and two references (last reading, slope extrapolation).
- **Round 2, tuned:** the same models, each with the same tuning budget (Section 10).

## 6. The two primary endpoints

I choose two numbers before I run anything, so I cannot pick the flattering one afterwards.

- **E1, discrimination:** average precision for `within_0_30` in the `not_low` view, pooled over 5-fold cross-validation. In plain terms: how well the model separates "a low is coming" from "no low is coming", when lows are rare.
- **E2, alarm burden:** false alarms per patient-day when the model catches 70 % of episodes at least 15 minutes ahead (an alarm on every reading). I set each threshold on the fold's development participants. In plain terms: how many false alarms a patient would hear for a useful early warning.

5-fold cross-validation over all 153 participants means every participant gets predictions from a model that never saw them, so the result does not rest on 23 test participants.

## 7. Primary comparisons and the decision rule

Each comparison is a paired participant bootstrap (1,000 resamples of all 153 participants): first model minus second model.

| | Comparison | Endpoints |
|---|---|---|
| C1 | BiLSTM minus random forest on Dave's features (the two published approaches) | E1, E2 |
| C2 | BiLSTM minus XGBoost on Dave's features | E1, E2 |
| C3 | Random forest on Dave's features minus slope extrapolation (learned model vs. device-style rule) | E2 |

**Why a decision rule.** A confidence interval that contains 0 does not show that two models are equal. It may only show that I have too little data. A rule that fixes in advance what counts as "the same" lets me say "equivalent" with evidence.

**The margin.** The margin is the smallest difference that would matter in practice. A difference smaller than the margin is not worth acting on. I set it before I see the results:

- **E1: 3 AP points.** That is about 6 % relative to a typical AP of about 50 %.
- **E2: 0.25 false alarms per patient-day.** That is one extra false alarm every 4 days.

These two numbers are my judgement, not a law. In the paper I state them as a choice and justify them in one sentence each. I will also report how the conclusions change with half and double the margin.

**The four outcomes.** I check them in this order:

1. *Different:* the 95 % interval excludes 0 and the estimate lies outside the margin.
2. *Small difference:* the interval excludes 0 but the estimate lies inside the margin.
3. *Equivalent:* the interval contains 0 and lies entirely within plus or minus the margin.
4. *Inconclusive:* anything else.

**Multiplicity.** I run five primary tests. More tests give more chances of a false finding. I report 95 % intervals as the main result and Bonferroni-adjusted 99 % intervals as a check. I call a conclusion fragile if it changes under the 99 % intervals.

## 8. Expectations

I write down what I expect before the analysis, so I can see afterwards where I was wrong. They come from the literature, not from the data.

- **For C1 and C2 on E1:** equivalent. Current glucose carries most of the signal, and Dave's engineered features give the random forest the same information that the BiLSTM learns from raw data.
- **For C1 on E2:** at most a small difference in favour of one model.
- **For C3 on E2:** the learned model gives clearly fewer false alarms than the slope rule, because the slope rule uses only the last 15 minutes and no context.

I have seen results of one 107/23/23 split before I wrote this section. The cross-validation, the external cohort and the tuned models give new evidence. I state this in the paper.

## 9. Secondary analyses

I report these with 95 % intervals and no decision rule:

- AUC and AP for every model, target and view, pooled over folds and per fold;
- how many folds favour each primary comparison (stability);
- model family with identical inputs (BiLSTM vs. random forest on raw readings), feature engineering (random forest on Dave's features vs. raw readings), and the value of sex, age and HbA1c;
- sensitivity, specificity, precision and false positives per patient-day at the development threshold for 90 % sensitivity;
- subgroups (severe lows below 54 mg/dL, and night-time: `within_0_30` in the `night_not_low` view);
- calibration (Brier skill score, calibration intercept and slope) of the out-of-fold probabilities, pooled and per fold. Pooling scores from five fold models assumes their probabilities are on a comparable scale; similar per-fold intercepts and slopes support this;
- the effect of evaluation choices: label definition, `not_low` vs. `all`, and the alarm rule (every reading vs. a 30-minute snooze). For the snooze rule I repeat the early-warning simulation of E2 with fold-specific thresholds and compare models at 50 % of episodes detected at least 15 minutes ahead, because no model can reach 70 % under a 30-minute snooze (Section 14).

## 10. External validation

- **Cohort:** REPLACE-BG, all 226 participants (Section 3). No REPLACE-BG data are used for training, tuning or thresholds.
- **Models:** the round-1 models of Section 5, trained once on the CITY training participants of the seed-42 split and applied unchanged. REPLACE-BG records sex, age and HbA1c, so every model is used in its full form, context included.
- **Day of week:** REPLACE-BG has no calendar dates, so the `day` feature of Dave's features is unknown.
  - I average each model's predicted probability over the seven possible weekdays. This marginalises the unknown feature and leaves the model unchanged.
  - The averaged model is the one validated, so its thresholds are also set with averaged predictions on the CITY development participants.
  - The feature contributes little: in the CITY cross-validation (`within_0_30`) it held about 0.3 % of the random forest's impurity importance and of XGBoost's gain, against about 1.7 % for the 2-hour SD.
  - The other models do not use the weekday.
- **Thresholds:** taken from the CITY development participants and applied unchanged.
- **Endpoints and comparisons:** E1 and E2 for C1 to C3, with a paired participant bootstrap over the 226 participants (1,000 resamples), and the decision rule and margins of Section 7.
- **Secondary:** the analyses of Section 9 where they apply, and how far each endpoint changes from the CITY cross-validation to REPLACE-BG.
- **Interpretation:** a model or ranking that holds on REPLACE-BG holds across age group (adolescents and young adults vs. adults), insulin delivery (mixed vs. pumps) and sensor generation (G5 vs. G4). REPLACE-BG cannot test generalisation to another sensor manufacturer, and I say so.

## 11. Tuning

Reviewers often ask: "did you tune every model equally?" To answer this, each family gets the same small budget.

- **Budget:** 20 trials per family, with Optuna (TPE sampler, seed 42).
- **Objective:** development-set AP for `within_0_30` in the `not_low` view.
- **Reuse:** I reuse the best settings for every target and every fold. I do not re-tune per fold.
- **Search spaces:**
  - Random forest: leaf size, features per split, rows per tree.
  - XGBoost: depth, learning rate, minimum child weight, subsampling, L2 penalty.
  - Logistic regression: C.
  - BiLSTM: learning rate, hidden units, batch size.

Round 2 repeats the cross-validation and the external validation with the tuned settings. Round 1 stays as the untuned baseline.

## 12. Device baseline (stretch goal)

This answers the question clinicians care about: do the models beat the alerts the patient already has?

- Each CGM reading inherits the alert settings of its device upload. I drop participants without recorded settings.
- A simulated device alarm fires while the current reading is at least 70 and one condition holds: glucose at or below the Low threshold; a 15-minute falling rate at or beyond the configured Fall rate; or, where enabled, glucose extrapolated 20 minutes ahead at or below 55 (an approximation of Dexcom's proprietary Urgent Low Soon).
- I set each model's threshold on the development participants to match the device's early-detection rate. Then I compare false alarms per patient-day as paired bootstrap differences.

Dexcom's real prediction is proprietary, so this is an approximation, and I say so.

## 13. Order of work and what to cut

I order the work by how much it adds per hour. If time runs out, I cut from the bottom.

1. **5-fold cross-validation** (about 3 h CPU and 10 h GPU). Without it, everything rests on 23 test participants.
2. **External validation on REPLACE-BG.** Reviewers expect it, because Shao's paper is about generalisation.
3. **Equal-budget tuning.** It removes the "you did not tune" objection.
4. **Device baseline.** It is the most original part, but also the most work.

The minimum publishable core is steps 1 and 2, with E1, E2 and C1 to C3.

## 14. Deviations

If I change this plan after I see results, I record the change in a separate commit with three facts: what changed, why, and which results I had already seen. I keep the original-plan results in the paper.

**Deviation 1: early-warning alarm rule.**

- *What changed:* in the single split, I moved the early-warning comparison from a 30-minute snooze rule to an alarm on every reading.
- *Why:* under a 30-minute snooze, no model can reach 70 % early detection.

**Deviation 2: external cohort (8 December 2026).**

- *What changed:*
  - REPLACE-BG (226 participants) replaces OhioT1DM (12) and Manchester (8) as the only external cohort.
  - Because REPLACE-BG records sex, age and HbA1c, the models are validated in their full form instead of glucose-only versions.
  - With 226 participants, the decision rule of Section 7 is applied to the external results. The original plan treated them as descriptive.
  - The unknown weekday is handled by averaging over the seven possible weekdays (Section 10).
  - Sections 2, 3, 10 and 13 were updated to match.
- *Why:*
  - With 12 and 8 participants, the original plan expected mostly inconclusive results, so the external validation could not support or contradict the CITY findings.
  - REPLACE-BG is large enough for the decision rule.
  - It uses the same sensor manufacturer, so a difference from CITY reflects population and sensor generation, not a change of manufacturer.
  - Its context factors allow the models of the main comparison to be tested as they are.
  - The cost is that generalisation to another sensor manufacturer (Medtronic, in OhioT1DM) is no longer tested.
- *Results already seen:*
  - The single-split exploration (October 2026) and the CITY 5-fold cross-validation (8 December 2026, `docs/results_cross_validation.md`).
  - No external results of any cohort had been produced. For REPLACE-BG, I had seen only data descriptions: numbers of participants and readings, share of positives and device types.
