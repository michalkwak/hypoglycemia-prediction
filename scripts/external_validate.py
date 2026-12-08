"""External validation on REPLACE-BG (docs/analysis_plan_paper.md, Section 10).

Trains every model and target that has no saved probabilities yet on the CITY training participants (seed-42 split),
applies them unchanged to all REPLACE-BG participants with thresholds from the CITY development participants, and
writes tables to results/external_validation_seed<N>/. See cgmhypo.comparison.external for the design.

    python scripts/external_validate.py                                 # train everything missing, then evaluate
    python scripts/external_validate.py --models bilstm --train-only    # GPU part: about 40 min per target
    python scripts/external_validate.py --models tabular --train-only   # CPU part; can run alongside
    python scripts/external_validate.py --models                        # evaluate only
    python scripts/external_validate.py --smoke                         # quick check, written to results/external_validation_seed42_smoke/

If the CITY cross-validation results exist (results/cross_validation_seed<N>/), the script also compares every model's
discrimination, alarm burden and primary endpoints between the two cohorts.
"""
import argparse
from dataclasses import replace

import pandas as pd

from cgmhypo import bilstm, metrics, settings, tabular
from cgmhypo.comparison import alarm_simulation, cross_validation as cv, data as cd, evaluation as ev, external, training
from cgmhypo.comparison.models import FEATURE_SETS, MODELS, TABULAR_MODELS
from cgmhypo.output import save_table
from cgmhypo.paths import RESULTS_DIR, results_dir

TRAINABLE = ["bilstm", *TABULAR_MODELS]
SNOOZE_RULE, SNOOZE_TARGET = "snooze_30", 0.5   # secondary alarm rule, as in the cross-validation


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="*", choices=[*TRAINABLE, "tabular"], default=TRAINABLE,
                        help="models to train; 'tabular' means all tabular models; none: only evaluate")
    parser.add_argument("--targets", nargs="+", choices=list(cd.TARGETS), default=cd.PAPER_TARGETS, help="targets to train and evaluate")
    parser.add_argument("--train-only", action="store_true", help="stop after training")
    parser.add_argument("--n-jobs", type=int, default=6, help="processes for the evaluation (each holds about 1.5 GB)")
    parser.add_argument("--smoke", action="store_true", help="a few participants per cohort, tiny models and 50 bootstrap resamples")
    parser.add_argument("--seed", type=int, default=settings.SEED, help=f"seed of every random choice (default {settings.SEED})")
    args = parser.parse_args()
    settings.SEED = args.seed
    train_models = [m for m in TRAINABLE if m in args.models or ("tabular" in args.models and m in TABULAR_MODELS)]

    config, smoke_parameters = bilstm.STABILISED, {}
    if args.smoke:
        config = replace(config, max_epochs=2, max_steps_per_epoch=200)
        smoke_parameters = tabular.SMOKE_PARAMETERS
        metrics.N_BOOTSTRAP = 50
    out = results_dir(external.EXPERIMENT, args.smoke)
    print(f"Seed {settings.SEED}; results in {out}")

    data = external.load(args.smoke)
    print(f"{len(data.readings):,} readings; {len(data.samples):,} prediction times", flush=True)
    data.participants[["cohort", "original_PtID", "PtID", "split"]].to_csv(out / "participants.csv", index=False)
    save_table(data.cleaning_summary, out / "cleaning_summary.csv", "Cleaning of the CGM readings")
    save_table(external.data_summary(data), out / "data_summary.csv", "Data: CITY training and development participants, REPLACE-BG")
    save_table(external.participant_summary(data), out / "participant_summary.csv", "Participants")

    order = list(FEATURE_SETS)
    cache = None
    for model in sorted((m for m in train_models if m in TABULAR_MODELS), key=lambda m: order.index(MODELS[m].features)):
        cache = external.fit_tabular(data, out, model, args.targets, smoke_parameters.get(MODELS[model].family), cache)
    del cache
    if "bilstm" in train_models:
        histories = training.train_bilstms(data, out, args.targets, config)
        save_table(bilstm.training_summary(histories), out / "bilstm_training_summary.csv", "BiLSTM training (CITY)")
    if args.train_only:
        return

    tables = ev.evaluation_tables(data)
    combos = [(model, target, view) for model in MODELS for target in args.targets for view in ev.VIEWS]
    if "within_0_30" in args.targets:
        combos += [(model, "severe_within_0_30", "not_low") for model in MODELS]
        combos += [(model, "within_0_30", "night_not_low") for model in MODELS]
    test_metrics, bootstraps = ev.evaluate_all(out, tables, combos, n_jobs=args.n_jobs)
    if test_metrics.empty:
        return
    test_metrics.to_csv(out / "test_metrics.csv", index=False)

    all_models = list(MODELS)
    eval_targets = [*args.targets, *(["severe_within_0_30"] if "within_0_30" in args.targets else [])]
    for view in ev.VIEWS:
        save_table(ev.results_table(test_metrics, view, targets=eval_targets, models=all_models), out / f"results_{view}.csv",
                   f"REPLACE-BG results, view {view}")
    if "within_0_30" in args.targets:
        save_table(ev.results_table(test_metrics, "night_not_low", targets=["within_0_30"], models=all_models), out / "results_night_not_low.csv",
                   "REPLACE-BG results, view night_not_low (23:00-06:00)")
    for target in args.targets:
        grid = pd.concat({metric: ev.model_grid(test_metrics, target, "not_low", metric) for metric in ["auc", "average_precision"]})
        save_table(grid, out / f"model_grid_{target}.csv", f"REPLACE-BG model grid, {target}, not_low (AUC above, AP below)")
    paired = ev.paired_differences(test_metrics, bootstraps, ev.CORE_PAIRS + ev.PAPER_PAIRS)
    paired.to_csv(out / "paired_differences.csv")
    save_table(paired.xs("not_low", level="view"), out / "paired_differences_not_low.csv", "REPLACE-BG paired differences (not_low)")
    save_table(ev.calibration_table(out, tables, all_models, args.targets), out / "calibration.csv", "Calibration on REPLACE-BG")

    early_results = early_bootstraps = None
    if "within_0_30" in args.targets:
        early_results, early_bootstraps = alarm_simulation.run_early(data, out, tables)
        early_results.to_csv(out / "alarm_early_detection.csv", index=False)
        summary = alarm_simulation.early_summary(early_results)
        rules = summary.index.get_level_values("alarm rule")
        save_table(summary[rules == cv.EARLY_RULE], out / "alarm_early_summary.csv",
                   "Early-warning alarms on REPLACE-BG, thresholds from CITY development participants (95% CIs)")
        save_table(summary[rules == SNOOZE_RULE], out / f"alarm_early_summary_{SNOOZE_RULE}.csv", f"Early-warning alarms under {SNOOZE_RULE}")
        save_table(alarm_simulation.paired_early_differences(early_results, early_bootstraps), out / "alarm_early_paired_differences.csv",
                   "Paired early-warning differences (70 %, every_reading)")
        save_table(alarm_simulation.paired_early_differences(early_results, early_bootstraps, primary=(SNOOZE_TARGET, SNOOZE_RULE)),
                   out / f"alarm_early_paired_differences_{SNOOZE_RULE}.csv",
                   f"Paired early-warning differences ({100 * SNOOZE_TARGET:.0f} %, {SNOOZE_RULE})")
        primary = cv.primary_endpoints(test_metrics, bootstraps, early_results, early_bootstraps)
        save_table(primary, out / "primary_endpoints.csv", "Primary endpoints on REPLACE-BG (docs/analysis_plan_paper.md, Sections 7 and 10)")

    cv_dir = RESULTS_DIR / f"cross_validation_seed{settings.SEED}"
    if not args.smoke and (cv_dir / "pooled_metrics.csv").exists():
        cv_metrics = pd.read_csv(cv_dir / "pooled_metrics.csv")
        save_table(external.transfer_table(test_metrics, cv_metrics), out / "transfer_not_low.csv",
                   "CITY cross-validation vs. REPLACE-BG, not_low (change in percentage points)")
        if early_results is not None and (cv_dir / "alarm_early_detection.csv").exists():
            save_table(external.alarm_transfer_table(early_results, pd.read_csv(cv_dir / "alarm_early_detection.csv")),
                       out / "transfer_alarms.csv", "Early-warning alarms, CITY cross-validation vs. REPLACE-BG (every_reading)")
        if early_results is not None and (cv_dir / "primary_endpoints.csv").exists():
            both = pd.concat({"CITY CV": pd.read_csv(cv_dir / "primary_endpoints.csv", index_col=[0, 1]), "REPLACE-BG": primary},
                             names=["cohort"]).reorder_levels([1, 2, 0]).sort_index()
            save_table(both, out / "transfer_primary_endpoints.csv", "Primary endpoints, CITY cross-validation vs. REPLACE-BG")
    print(f"\nResults in {out}")


if __name__ == "__main__":
    main()
