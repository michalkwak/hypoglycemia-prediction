# Analysis plan: thesis experiment

I will conduct a small comparison experiment. It will be a controlled test one of my thesis points that the three studies cannot be compared directly, so I compare their model families myself, under identical conditions.

## 1. Research questions

1. **Model family:** When the data, labels and participants are identical, does the model family (random forest, BiLSTM, XGBoost, logistic regression) change how well hypoglycaemia is predicted?
2. **Evaluation choices:** How much do evaluation choices change the results? I look at two from the Background section in my thesis : the label definition ("within 30 minutes" vs "exactly at 30 minutes") and whether times that are already low are included.
3. **Alarms:** What do the predictions mean as real-time alarms? How many false alarms does a patient get, and how early does the warning come?

## 2. Data

- **CITY trial:** 153 adolescents and young adults (age 14 to under 25) with type 1 diabetes, Dexcom G5 sensor, 5-minute readings. The data are public and Duckworth et al. used it in their paper. I state all findings as findings on this data set. I won't claim that one model family is better in general.
- **Cleaning:** I drop calibration records, repeated timestamps and second uploads of the same reading (a reading less than 4 minutes after the previous one). I start a new segment after every gap longer than 7.5 minutes (so no input or target window crosses a gap and I do not interpolate)

## 3. The main prediction task

- **Prediction time:** a reading with 6 hours of complete history and 60 minutes of complete future in the same segment.
- **Hypoglycaemia:** a reading below 70 mg/dL. A reading of exactly 70 counts as not low.
- **Primary target, `within_0_30`:** any reading below 70 in the next 30 minutes (H = 6).
- **Secondary targets:**
  - `within_45_60`: any reading below 70 between 45 and 60 minutes ahead (Dave's longer window).
  - `at_30`: the reading exactly 30 minutes ahead is below 70 (Shao's definition).
- **Primary view, `not_low`:** I evaluate only at times where the current reading is at least 70. When glucose is already low, the device alarm is already active, so predicting "low soon" is trivial (just like Duckworth et al. where they also remove these times)
- **Second view, `all`:** every prediction time, as Dave et al. and Shao et al. report. I use it only to show how much the choice of view matters.
- **Training:** I train on all prediction times and restrict only the evaluation, as Dave and Shao did.

## 4. Models

I will use fixed settings before I look at any comparison result (no tuning afterwards)

| Model | Input |
|---|---|
| Random forest (Dave) | Dave's 9 features (4 h of CGM, hour, day of week) |
| BiLSTM (Shao) | raw 6 h of readings (72 values) + sex, age, HbA1c |
| XGBoost (Duckworth's model family) | Dave's 9 features |
| Logistic regression | Dave's 9 features |
| Last reading (no training) | current glucose |
| Slope extrapolation (no training) | glucose extended along its 15-minute slope (what CGM sensors use in practice) |

## 5. Evaluation

- **Split:** I split the participants 70/15/15 into training, development and test sets (107, 23, 23; seed 42). No participant appears in two sets. The development set is for early stopping and every threshold. I never use the test set for a choice.
- **Metrics:**
  - AUC: the chance that a random "low soon" time gets a higher score than a random "not low" time (it does not depend on how rare lows are)
  - Average precision (AP): how precise the alarms are across all thresholds (it depends on how rare lows are, so I always report the occurance rate next to it)
- **Uncertainty:** 95 % confidence intervals from a participant bootstrap (1,000 resamples of the test participants). I resample whole participants, because readings from one person are strongly correlated.
- **Comparing two models:** I take the difference on the same resamples (a paired difference). But if the 95 % interval of the difference contains 0, I won't claim that one model is better.
- **Alarm simulation:** an alarm goes off only while the current reading is at least 70. An episode is a first reading below 70 after 30 minutes without one. I count an episode as detected early if an alarm fires 15 to 30 minutes before it starts. I report false alarms per patient-day.

## 6. What I will report

1. **Set-up table:** data, prediction times, split and prevalence.
2. **Main comparison:** Dave's random forest vs Shao's BiLSTM, with XGBoost and logistic regression added, on the three targets. Table with AUC and AP with confidence intervals, and the paired differences
3. **Evaluation choices:** one small table with the effect of the label definition and of the `not_low` vs `all` view
4. **Alarms:** false alarms per patient-day at a fixed share of episodes detected early, for the models and the two references

## 7. My hypothesis

After reviewing more of the literature, here's what I expect:

- The models will discriminate similarly, because current glucose carries most of the signal. Shao reports that the BiLSTM beats a random forest, but Dave's random forest used engineered features, so the gap may not be as big or even at all
- Changing the label or including already-low times might change the numbers more than changing the actual model
- A learned model will give fewer false alarms than the slope extrapolation at the same early-warning rate

## 8. What I leave out

If all works well, I would still like to work on it in more detail after the thesis and shift my focus on (maybe) writing a more extensive research
paper aimed for publication. I've done some initial planning and here's what I would probably need to do:

- 5-fold cross-validation (I'll add it only if it finishes before the deadline)
- external validation on OhioT1DM and Manchester datasets
- hyperparameter tuning
- the simulation of the participants' own device alerts
- formal margins, decision categories and multiplicity corrections

## 9. Limitations

- One cohort of young people with poor glycaemic control and one sensor type
- One split with 23 test participants
- No insulin or carbohydrate data, so Dave's insulin approach is impossible
- No tuning and a modified training recipe for the BiLSTM (I experimented a bit and Shao's recipe diverged on CITY, so I add gradient clipping, a falling learning rate and early stopping on the development loss)
- Offline simulation with one prediction every 5 minutes.
- CITY shifts the dates for anonymity (clock times and the weekly cycle are correct)

## 10. Running the experiment

```{python}
powercfg /change standby-timeout-ac 0
$env:PYTHONUNBUFFERED = "1"
New-Item -ItemType Directory -Force results/comparison_seed42 | Out-Null
python scripts/compare_models.py --thesis *>&1 | Tee-Object results/comparison_seed42/log.txt
powercfg /change standby-timeout-ac 30
```
