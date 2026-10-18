"""Random forest (Dave et al.) vs. BiLSTM (Shao et al.) on identical CITY rows.

Fits every model and target that has no saved probabilities yet, scores them on the test participants, runs the alarm
simulation and writes tables and figures to results/comparison/.

    python scripts/compare_models.py                              # everything (6 BiLSTM runs of 30-60 min each)
    python scripts/compare_models.py --targets within_0_30 at_30  # train only these targets
    python scripts/compare_models.py --train random_forest        # fit forests only; evaluate what exists
    python scripts/compare_models.py --smoke                      # quick check, written to results/comparison_smoke/
"""
import argparse
from dataclasses import replace

import pandas as pd

from cgmhypo import bilstm, forest, metrics
from cgmhypo.comparison import alarm_simulation, data as cd, evaluation as ev, figures, training
from cgmhypo.output import save_figure, save_table
from cgmhypo.paths import RESULTS_DIR, results_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--targets", nargs="+", choices=list(cd.TARGETS), default=list(cd.TARGETS), help="targets to train")
    parser.add_argument("--train", nargs="*", choices=["bilstm", "random_forest"], default=["bilstm", "random_forest"],
                        help="model families to train (none: only evaluate what exists)")
    parser.add_argument("--train-only", action="store_true", help="stop after training")
    parser.add_argument("--smoke", action="store_true", help="a few participants, tiny models and 50 bootstrap resamples")
    args = parser.parse_args()

    config, rf_parameters, n_thresholds = bilstm.STABILISED, forest.RF_PARAMETERS, alarm_simulation.N_THRESHOLDS
    if args.smoke:
        config = replace(config, max_epochs=2, max_steps_per_epoch=200)
        rf_parameters, n_thresholds = forest.SMOKE_RF_PARAMETERS, 20
        metrics.N_BOOTSTRAP = 50
    out = results_dir(cd.EXPERIMENT, args.smoke)

    data = cd.load(args.smoke)
    print(f"{len(data.readings):,} readings from {len(data.participants)} participants; {len(data.samples):,} prediction times")
    data.participants[["PtID", "split"]].to_csv(out / "split.csv", index=False)
    replication_split = RESULTS_DIR / "shao_replication" / "split.csv"
    if replication_split.exists() and not args.smoke:
        replication = pd.read_csv(replication_split).set_index("PtID")["split"]
        assert (data.participants.set_index("PtID")["split"] == replication.reindex(data.participants["PtID"])).all()
        print("Split identical to the replication")
    save_table(cd.hba1c_test_weekdays(data), out / "hba1c_test_weekdays.csv", "Weekdays of local HbA1c tests")
    save_table(cd.data_summary(data), out / "data_summary.csv", "Data summary")

    if "random_forest" in args.train:
        importance = training.fit_forests(data, out, args.targets, rf_parameters)
        save_table(importance, out / "rf_feature_importance.csv",
                   "Mean decrease in impurity (Dave et al.'s ranks: hour, sd_2hr, day, glucose, diff_10, sd_4hr, max_neg, pos, max_pos)")
    if "bilstm" in args.train:
        histories = training.train_bilstms(data, out, args.targets, config)
        save_table(bilstm.training_summary(histories), out / "bilstm_training_summary.csv", "BiLSTM training")
    if args.train_only:
        return

    tables = ev.evaluation_tables(data)
    test_metrics, bootstraps = ev.evaluate_all(out, tables)
    test_metrics.to_csv(out / "test_metrics.csv", index=False)
    for view in ev.VIEWS:
        save_table(ev.results_table(test_metrics, view), out / f"results_{view}.csv", f"Results, view {view}")
    save_table(ev.operating_points(test_metrics), out / "operating_points_not_low.csv", "Operating points (not_low)")
    save_table(ev.dave_comparison(test_metrics), out / "comparison_with_dave.csv", "Comparison with Dave et al.")
    save_table(ev.results_table(test_metrics, "not_low", targets=["at_30", "within_0_30", "within_15_30"]),
               out / "label_definitions_not_low.csv", "Label definitions on identical rows (not_low)")
    paired = ev.paired_differences(test_metrics, bootstraps)
    paired.to_csv(out / "paired_differences.csv")
    save_table(paired.xs("not_low", level="view"), out / "paired_differences_not_low.csv", "Paired differences (not_low)")

    alarm_results, alarm_curves = alarm_simulation.run(data, out, tables, n_thresholds=n_thresholds)
    alarm_results.to_csv(out / "alarm_simulation.csv", index=False)
    alarm_curves.to_csv(out / "alarm_curves_test.csv", index=False)
    save_table(alarm_simulation.summary(alarm_results), out / "alarm_summary.csv", "Alarm simulation (test participants)")

    bilstm_histories = {target: pd.read_csv(out / "bilstm" / target / "history.csv")
                        for target in cd.TARGETS if (out / "bilstm" / target / "history.csv").exists()}
    if bilstm_histories:
        save_figure(figures.bilstm_training(bilstm_histories), out / "bilstm_training.png")
    save_figure(figures.windows_auc_ap(test_metrics), out / "windows_auc_ap.png")
    save_figure(figures.precision_recall(out, tables, test_metrics), out / "precision_recall_within_0_30.png")
    save_figure(figures.alarm_rules(alarm_results, alarm_curves), out / "alarm_rules.png")
    print(f"\nResults in {out}")


if __name__ == "__main__":
    main()
