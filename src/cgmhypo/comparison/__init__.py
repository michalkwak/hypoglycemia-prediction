"""Model families and input representations on identical CITY rows.

The thesis comparison is Dave et al.'s random forest (2021) vs. Shao et al.'s BiLSTM (2024). It is widened into a
grid of input representation x model family with two untrained references (see comparison.models).

Prediction times: a CGM reading with 71 earlier and 12 later readings in the same segment, that is, 6 h of history
including t and 60 min of complete future. Every model, target and metric uses exactly these rows.
Split: participants 70/15/15 with the replication's seed (the same 107/23/23 participants).

Targets (one reading = 5 min, hypoglycaemia = a reading below 70 mg/dL):
- `within_0_15`, `within_15_30`, `within_30_45`, `within_45_60`: Dave et al.'s interval windows (their Table 3).
- `within_0_30`: any reading in the next 30 min below 70 (thesis equation 2.3); the alarm simulation's target.
- `at_30`: the reading exactly 30 min ahead (thesis equation 2.4), as in Shao et al. and Dave et al.'s Table 4.

Views: `not_low` (primary) keeps prediction times where the current reading is at least 70 mg/dL; `all` keeps every
prediction time. Both models are trained on all prediction times of the training participants.

Models: one per target. The BiLSTM and Dave et al.'s forest are trained for all six targets, the other models for
within_0_30, within_45_60 and at_30 (scripts/compare_models.py: PAPER_TARGETS).
- Random forest on Dave et al.'s nine VIP-selected features (see cgmhypo.features and cgmhypo.tabular).
- BiLSTM: the replication's architecture with the stabilised recipe (cgmhypo.bilstm.STABILISED). The classes describe
  the lowest reading of the target window: not low, 54-69 mg/dL, below 54 mg/dL. The risk score is P(54-69) + P(<54).
  The recipe was fixed before any results of this experiment were seen.
- `last_reading` reference: the negated current reading.

Metrics on test participants: prevalence, AUC (DeLong and patient-bootstrap CIs), AP (patient-bootstrap CI);
development-set thresholds for 80/90/95 % sensitivity applied to the test set; a Youden threshold on the test set only
to compare with Dave et al.; paired differences on the same bootstrap resamples; and an alarm simulation.
"""
