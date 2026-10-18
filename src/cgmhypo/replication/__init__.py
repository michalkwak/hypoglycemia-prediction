"""Reproduction of Shao et al.'s BiLSTM (JMIR Med Inform 2024;12:e56909) on the CITY data.

Taken from the paper:
- Target: the class of one CGM reading: non-hypoglycaemic (> 70 mg/dL), mild (54-70 mg/dL) or severe (< 54 mg/dL).
- Input: the 72 CGM readings from -390 to -30 min before the target (6 h, prediction horizon 30 min), plus context.
- Each participant's CGM is cut into segments wherever a reading is missing. Every reading with a complete input
  window inside its segment is a target.
- Participants are split at random into training, development and test sets at 7 : 1.5 : 1.5.
- Model: bidirectional LSTM, 128 cells per direction, context factors, softmax over the three classes.
- Training: RMSprop, batch size 64, stop when development accuracy has not increased for 10 epochs.
- Evaluation: AUC per level with DeLong CIs, and specificity at 90 % (mild) and 95 % (severe) sensitivity.

Not specified in the paper, chosen here: context factors join the final LSTM states before one dense softmax layer;
Keras defaults wherever the paper is silent; early stopping restores the best epoch; at most 100 epochs; "AUC at the
mild level" is read as one-vs-rest; the specificity threshold is set on the test set (as the paper appears to do) and,
separately, on the development set.

Adapted to CITY: diabetes type is dropped from the context factors (everyone has type 1 diabetes). The context
factors are sex, age at enrolment and the most recent local HbA1c.

Added: patient-level bootstrap CIs, a run that stops on development loss, the last input reading as a reference
score, an optional `stabilised` run, paired AUC differences, and precision and false positives per patient-day.
"""
