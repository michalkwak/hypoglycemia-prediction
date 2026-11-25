"""Model families and input representations for hypoglycaemia prediction on identical CITY rows.

Fits every model and target that has no saved probabilities yet, scores them on the test participants, runs the alarm
simulation and writes tables and figures to results/comparison_seed<N>/ (N: --seed, default 123).

    python scripts/compare_models.py                                  # everything
    python scripts/compare_models.py --models random_forest_raw       # train only this model (others are evaluated if present)
    python scripts/compare_models.py --models                         # train nothing; evaluate what exists
    python scripts/compare_models.py --smoke                          # quick check, written to results/comparison_seed42_smoke/
    python scripts/compare_models.py --thesis                         # the thesis experiment

--thesis trains only the models and targets of docs/analysis_plan_thesis.md: Dave et al.'s random forest, Shao et al.'s
BiLSTM, XGBoost and logistic regression on Dave et al.'s features, on within_0_30, within_45_60 and at_30 (the two
references need no training). They share the folder of the run's seed, so a later full run adds the remaining models
without retraining these. A results folder refuses a second seed (see cgmhypo.paths.results_dir).

The BiLSTM and Dave et al.'s random forest are trained for all six targets (the thesis comparison). The other models
are trained for PAPER_TARGETS only, unless --targets is given.
"""
import argparse
from dataclasses import replace

import pandas as pd

from cgmhypo import bilstm, metrics, settings, tabular
from cgmhypo.comparison import alarm_simulation, data as cd, evaluation as ev, figures, training
from cgmhypo.comparison.models import CORE_MODELS, FEATURE_SETS, MODELS, TABULAR_MODELS
from cgmhypo.output import save_figure, save_table
from cgmhypo.paths import RESULTS_DIR, results_dir

PAPER_TARGETS = cd.PAPER_TARGETS
TRAINABLE = ["bilstm", *TABULAR_MODELS]
THESIS_MODELS = ["bilstm", "random_forest", "xgboost", "logistic"]


def default_targets(model):
    return list(cd.TARGETS) if model in ("bilstm", "random_forest") else PAPER_TARGETS


def evaluation_combos():
    combos = [(model, target, view) for model in CORE_MODELS for target in cd.TARGETS for view in ev.VIEWS]
    combos += [(model, target, view) for model in MODELS for target in PAPER_TARGETS for view in ev.VIEWS]
    combos += [(model, "within_0_30", "night_not_low") for model in MODELS]
    combos += [(model, "severe_within_0_30", "not_low") for model in MODELS]
    return list(dict.fromkeys(combos))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="*", choices=TRAINABLE, default=TRAINABLE, help="models to train (none: only evaluate)")
    parser.add_argument("--targets", nargs="+", choices=list(cd.TARGETS), help="targets to train (default: per model, see above)")
    parser.add_argument("--train-only", action="store_true", help="stop after training")
    parser.add_argument("--seed", type=int, default=settings.SEED, help=f"seed of every random choice (default {settings.SEED})")
    parser.add_argument("--thesis", action="store_true", help=f"train only the thesis models ({', '.join(THESIS_MODELS)}) on {', '.join(PAPER_TARGETS)}")
    parser.add_argument("--smoke", action="store_true", help="a few participants, tiny models and 50 bootstrap resamples")
    args = parser.parse_args()
    settings.SEED = args.seed
    if args.thesis:
        args.models = [m for m in THESIS_MODELS if m in args.models]
        args.targets = args.targets or PAPER_TARGETS

    config, n_thresholds, smoke_parameters = bilstm.STABILISED, alarm_simulation.N_THRESHOLDS, {}
    if args.smoke:
        config = replace(config, max_epochs=2, max_steps_per_epoch=200)
        n_thresholds, smoke_parameters = 20, tabular.SMOKE_PARAMETERS
        metrics.N_BOOTSTRAP = 50
    out = results_dir(cd.EXPERIMENT, args.smoke)
    print(f"Seed {settings.SEED}; results in {out}")

    data = cd.load(args.smoke)
    print(f"{len(data.readings):,} readings from {len(data.participants)} participants; {len(data.samples):,} prediction times")
    data.participants[["PtID", "split"]].to_csv(out / "split.csv", index=False)
    replication_split = RESULTS_DIR / f"shao_replication_seed{settings.SEED}" / "split.csv"
    if replication_split.exists() and not args.smoke:
        replication = pd.read_csv(replication_split).set_index("PtID")["split"]
        assert (data.participants.set_index("PtID")["split"] == replication.reindex(data.participants["PtID"])).all()
        print("Split identical to the replication")
    save_table(cd.hba1c_test_weekdays(data), out / "hba1c_test_weekdays.csv", "Weekdays of local HbA1c tests")
    save_table(cd.data_summary(data), out / "data_summary.csv", "Data summary")

    cache = None
    order = list(FEATURE_SETS)
    for model in sorted((m for m in TABULAR_MODELS if m in args.models), key=lambda m: order.index(MODELS[m].features)):   # each matrix built once
        family = MODELS[model].family
        cache = training.fit_tabular(data, out, model, args.targets or default_targets(model), smoke_parameters.get(family), cache)
    del cache
    if (out / "random_forest").exists():
        save_table(training.importance_table(out, "random_forest", cd.TARGETS), out / "rf_feature_importance.csv",
                   "Mean decrease in impurity (Dave et al.'s ranks: hour, sd_2hr, day, glucose, diff_10, sd_4hr, max_neg, pos, max_pos)")
    if "bilstm" in args.models:
        histories = training.train_bilstms(data, out, args.targets or default_targets("bilstm"), config)
        save_table(bilstm.training_summary(histories), out / "bilstm_training_summary.csv", "BiLSTM training")
    if args.train_only:
        return

    tables = ev.evaluation_tables(data)
    test_metrics, bootstraps = ev.evaluate_all(out, tables, evaluation_combos())
    test_metrics.to_csv(out / "test_metrics.csv", index=False)

    # The thesis comparison: BiLSTM, Dave et al.'s random forest and the last reading
    for view in ev.VIEWS:
        save_table(ev.results_table(test_metrics, view), out / f"results_{view}.csv", f"Results, view {view}")
    save_table(ev.operating_points(test_metrics), out / "operating_points_not_low.csv", "Operating points (not_low)")
    save_table(ev.dave_comparison(test_metrics), out / "comparison_with_dave.csv", "Comparison with Dave et al.")
    save_table(ev.results_table(test_metrics, "not_low", targets=["at_30", "within_0_30", "within_15_30"]),
               out / "label_definitions_not_low.csv", "Label definitions on identical rows (not_low)")
    save_table(ev.evaluation_choices_table(test_metrics, [*THESIS_MODELS, "slope_extrapolation", "last_reading"]),
               out / "evaluation_choices.csv", "Evaluation choices: label definition and view, same models and rows")

    # All models: representation x family grid, subgroups, calibration
    for target in PAPER_TARGETS:
        grid = pd.concat({metric: ev.model_grid(test_metrics, target, "not_low", metric) for metric in ["auc", "average_precision"]})
        save_table(grid, out / f"model_grid_{target}.csv", f"Model grid, {target}, not_low (AUC above, AP below)")
    all_models = list(MODELS)
    save_table(ev.results_table(test_metrics, "not_low", targets=PAPER_TARGETS, models=all_models), out / "results_all_models_not_low.csv",
               "All models, view not_low")
    save_table(ev.results_table(test_metrics, "night_not_low", targets=["within_0_30"], models=all_models), out / "results_night_not_low.csv",
               "Night (23:00-06:00), view not_low")
    save_table(ev.results_table(test_metrics, "not_low", targets=["severe_within_0_30"], models=all_models), out / "results_severe_not_low.csv",
               "Below 54 mg/dL within 30 min, ranked with the below-70 score, view not_low")
    save_table(ev.calibration_table(out, tables, all_models, PAPER_TARGETS), out / "calibration.csv", "Calibration (test participants)")
    paired = ev.paired_differences(test_metrics, bootstraps)
    paired.to_csv(out / "paired_differences.csv")
    save_table(paired.xs("not_low", level="view"), out / "paired_differences_not_low.csv", "Paired differences (not_low)")

    alarm_results, alarm_curves, alarm_bootstraps = alarm_simulation.run(data, out, tables, n_thresholds=n_thresholds)
    alarm_results.to_csv(out / "alarm_simulation.csv", index=False)
    alarm_curves.to_csv(out / "alarm_curves_test.csv", index=False)
    save_table(alarm_simulation.summary(alarm_results), out / "alarm_summary.csv", "Alarm simulation (test participants, 95% CIs)")
    save_table(alarm_simulation.paired_alarm_differences(alarm_results, alarm_bootstraps), out / "alarm_paired_differences.csv",
               "Paired alarm differences")
    early_results, early_bootstraps = alarm_simulation.run_early(data, out, tables)
    early_results.to_csv(out / "alarm_early_detection.csv", index=False)
    save_table(alarm_simulation.early_summary(early_results), out / "alarm_early_summary.csv",
               "Thresholds for detection at least 15 min ahead (test participants, 95% CIs)")
    target, rule = alarm_simulation.EARLY_PRIMARY
    save_table(alarm_simulation.paired_early_differences(early_results, early_bootstraps), out / "alarm_early_paired_differences.csv",
               f"Paired differences at {target:.0%} early detection, rule {rule}")

    bilstm_histories = {target: pd.read_csv(out / "bilstm" / target / "history.csv")
                        for target in cd.TARGETS if (out / "bilstm" / target / "history.csv").exists()}
    if bilstm_histories:
        save_figure(figures.bilstm_training(bilstm_histories), out / "bilstm_training.png")
    save_figure(figures.windows_auc_ap(test_metrics), out / "windows_auc_ap.png")
    save_figure(figures.precision_recall(out, tables, test_metrics), out / "precision_recall_within_0_30.png")
    save_figure(figures.alarm_rules(alarm_results, alarm_curves), out / "alarm_rules.png")
    save_figure(figures.model_grid(test_metrics, "within_0_30", "not_low"), out / "model_grid_within_0_30.png")
    save_figure(figures.early_detection(alarm_curves, early_results), out / "alarm_early_detection.png")
    save_figure(figures.calibration(out, tables, ["bilstm", "random_forest", "random_forest_raw", "xgboost", "logistic"], "within_0_30"),
                out / "calibration_within_0_30.png")
    print(f"\nResults in {out}")


if __name__ == "__main__":
    main()
