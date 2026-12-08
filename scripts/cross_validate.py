"""5-fold participant-level cross-validation of the comparison models.

Trains every model, target and fold that has no saved probabilities yet, then evaluates the pooled out-of-fold
predictions and writes tables and figures to results/cross_validation_seed<N>/. See cgmhypo.comparison.cross_validation for
the design.

    python scripts/cross_validate.py                                 # train everything missing, then evaluate
    python scripts/cross_validate.py --models bilstm --train-only    # GPU part: about 40 min per target and fold
    python scripts/cross_validate.py --models tabular --train-only   # CPU part (about 3 h); can run alongside
    python scripts/cross_validate.py --models                        # evaluate only
    python scripts/cross_validate.py --smoke                         # quick check, written to results/cross_validation_seed42_smoke/
    python scripts/cross_validate.py --figures-only                  # redraw the figures of a finished run

The models are evaluated only once they exist in every fold.
"""
import argparse
from dataclasses import replace

import pandas as pd

from cgmhypo import bilstm, metrics, settings, tabular
from cgmhypo.comparison import alarm_simulation, cross_validation as cv, data as cd, evaluation as ev, figures, training
from cgmhypo.comparison.evaluation import MODEL_LABELS
from cgmhypo.comparison.models import FEATURE_SETS, MODELS, TABULAR_MODELS
from cgmhypo.output import save_figure, save_table
from cgmhypo.paths import results_dir

TRAINABLE = ["bilstm", *TABULAR_MODELS]
SNOOZE_RULE, SNOOZE_TARGET = "snooze_30", 0.5   # secondary alarm rule; 70 % early detection is out of reach under a snooze
CURVE_MODELS = ["bilstm", "random_forest", "last_reading", "xgboost", "logistic", "slope_extrapolation"]   # first three: the core colours
CALIBRATION_MODELS = ["bilstm", "random_forest", "xgboost", "logistic", "random_forest_raw"]


def save_figures(pooled, cv_dir, targets):
    """Every figure of a finished run, drawn from its tables and the out-of-fold scores."""
    test_metrics = pd.read_csv(cv_dir / "pooled_metrics.csv")
    folds = sorted(pooled.splits)
    for target, view in sorted(set(zip(test_metrics["target"], test_metrics["view"]))):
        if view != "all" or target == "within_0_30":
            name = f"folds_{target}.png" if view == "not_low" else f"folds_{target}_{view}.png"
            save_figure(figures.cv_folds(test_metrics, target, view, folds), cv_dir / name)
    for target in targets:
        save_figure(figures.model_grid(test_metrics, target, "not_low"), cv_dir / f"model_grid_{target}.png")
    paired = pd.read_csv(cv_dir / "paired_differences_not_low.csv", index_col=[0, 1, 2])
    save_figure(figures.paired_differences(paired, "Pooled paired differences, view not_low (95% CIs)"), cv_dir / "paired_differences_not_low.png")
    if (cv_dir / "primary_endpoints.csv").exists():
        save_figure(figures.primary_endpoints(pd.read_csv(cv_dir / "primary_endpoints.csv", index_col=[0, 1])), cv_dir / "primary_endpoints.png")
    for rule, suffix in [(cv.EARLY_RULE, ""), (SNOOZE_RULE, f"_{SNOOZE_RULE}")]:
        if (cv_dir / f"alarm_early_detection{suffix}.csv").exists():
            early = pd.read_csv(cv_dir / f"alarm_early_detection{suffix}.csv")
            save_figure(figures.early_alarm_burden(early, rule), cv_dir / f"alarm_early_burden{suffix}.png")

    if "within_0_30" not in targets:
        return
    target, view = "within_0_30", "not_low"
    mask = ev.view_mask(pooled.full, view)
    positive = ev.positives(pooled.full, target)[mask]
    trained = [m for m in MODELS if cv.is_trained(cv_dir, pooled.splits, m, target)]
    out_of_fold = {m: pooled.scores(m, target)[0][mask] for m in dict.fromkeys(CURVE_MODELS + CALIBRATION_MODELS) if m in trained}
    save_figure(figures.precision_recall_curves({m: out_of_fold[m] for m in CURVE_MODELS if m in out_of_fold}, positive, test_metrics, target, view,
                                                f"Precision-recall, {target}, view {view}, pooled out-of-fold\n(dots: each fold's 90% dev threshold)"),
                cv_dir / f"precision_recall_{target}.png")
    save_figure(figures.calibration_curves({MODEL_LABELS[m]: out_of_fold[m] for m in CALIBRATION_MODELS if m in out_of_fold}, positive,
                                           f"Calibration, {target}, view {view}, pooled out-of-fold"),
                cv_dir / f"calibration_{target}.png")
    by_fold = {MODEL_LABELS[m]: out_of_fold[m] for m in ["bilstm", "random_forest"] if m in out_of_fold}
    if by_fold:
        save_figure(figures.calibration_by_fold(by_fold, positive, pooled.fold[mask], f"Calibration per fold, {target}, view {view}"),
                    cv_dir / f"calibration_by_fold_{target}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="*", choices=[*TRAINABLE, "tabular"], default=TRAINABLE,
                        help="models to train; 'tabular' means all tabular models; none: only evaluate")
    parser.add_argument("--targets", nargs="+", choices=list(cd.TARGETS), default=cd.PAPER_TARGETS, help="targets to train and evaluate")
    parser.add_argument("--folds", nargs="+", type=int, choices=range(cv.N_FOLDS), help="folds to train (default: all)")
    parser.add_argument("--train-only", action="store_true", help="stop after training")
    parser.add_argument("--n-jobs", type=int, default=6, help="processes for the pooled evaluation (each holds about 1 GB)")
    parser.add_argument("--figures-only", action="store_true", help="only redraw the figures of a finished run")
    parser.add_argument("--smoke", action="store_true", help="a few participants, tiny models and 50 bootstrap resamples")
    parser.add_argument("--seed", type=int, default=settings.SEED, help=f"seed of every random choice (default {settings.SEED})")
    args = parser.parse_args()
    settings.SEED = args.seed
    train_models = [m for m in TRAINABLE if m in args.models or ("tabular" in args.models and m in TABULAR_MODELS)]

    config, smoke_parameters = bilstm.STABILISED, {}
    if args.smoke:
        config = replace(config, max_epochs=2, max_steps_per_epoch=200)
        smoke_parameters = tabular.SMOKE_PARAMETERS
        metrics.N_BOOTSTRAP = 50
    cv_dir = results_dir("cross_validation", args.smoke)

    data = cd.load(args.smoke)
    if args.figures_only:
        splits = cv.fold_splits(pd.read_csv(cv_dir / "folds.csv"))
        save_figures(cv.Pooled(data, cv_dir, splits), cv_dir, args.targets)
        return
    folds = cv.assign_folds(data)
    folds.to_csv(cv_dir / "folds.csv", index=False)
    splits = cv.fold_splits(folds)
    save_table(cv.fold_summary(data, splits), cv_dir / "fold_summary.csv", "Folds")

    order = list(FEATURE_SETS)
    tabular_models = sorted((m for m in train_models if m in TABULAR_MODELS), key=lambda m: order.index(MODELS[m].features))
    for k in args.folds if args.folds is not None else sorted(splits):
        print(f"\n=== Fold {k}", flush=True)
        fold = cv.fold_data(data, splits[k])
        out = cv.fold_dir(cv_dir, k)
        out.mkdir(exist_ok=True)
        fold.participants[["PtID", "split"]].to_csv(out / "split.csv", index=False)
        cache = None
        for model in tabular_models:
            cache = training.fit_tabular(fold, out, model, args.targets, smoke_parameters.get(MODELS[model].family), cache)
        del cache
        if "bilstm" in train_models:
            training.train_bilstms(fold, out, args.targets, config)
    if args.train_only:
        return

    pooled = cv.Pooled(data, cv_dir, splits)
    combos = [(model, target, view) for model in MODELS for target in args.targets for view in ev.VIEWS]
    if "within_0_30" in args.targets:
        combos += [(model, "severe_within_0_30", "not_low") for model in MODELS]
        combos += [(model, "within_0_30", "night_not_low") for model in MODELS]
    missing = sorted({(model, target) for model, target, _ in combos if not cv.is_trained(cv_dir, splits, model, target)})
    if missing:
        print("Not yet trained in every fold, skipped:", ", ".join(f"{model}/{target}" for model, target in missing))
    test_metrics, bootstraps = cv.evaluate_pooled(pooled, combos, args.n_jobs)
    if test_metrics.empty:
        return
    test_metrics.to_csv(cv_dir / "pooled_metrics.csv", index=False)

    all_models = list(MODELS)
    eval_targets = [*args.targets, *(["severe_within_0_30"] if "within_0_30" in args.targets else [])]
    for view in ev.VIEWS:
        save_table(ev.results_table(test_metrics, view, targets=eval_targets, models=all_models), cv_dir / f"results_{view}.csv",
                   f"Pooled out-of-fold results, view {view}")
    if "within_0_30" in args.targets:
        save_table(ev.results_table(test_metrics, "night_not_low", targets=["within_0_30"], models=all_models), cv_dir / "results_night_not_low.csv",
                   "Pooled out-of-fold results, view night_not_low (23:00-06:00)")
    for target in args.targets:
        grid = pd.concat({metric: ev.model_grid(test_metrics, target, "not_low", metric) for metric in ["auc", "average_precision"]})
        save_table(grid, cv_dir / f"model_grid_{target}.csv", f"Pooled model grid, {target}, not_low (AUC above, AP below)")
    save_table(cv.fold_table(test_metrics, sorted(splits)), cv_dir / "per_fold.csv", "Per-fold AUC and AP")
    pairs = ev.CORE_PAIRS + ev.PAPER_PAIRS
    paired = ev.paired_differences(test_metrics, bootstraps, pairs)
    paired.to_csv(cv_dir / "paired_differences.csv")
    save_table(paired.xs("not_low", level="view"), cv_dir / "paired_differences_not_low.csv", "Pooled paired differences (not_low)")
    save_table(cv.calibration_table(pooled, all_models, args.targets), cv_dir / "calibration.csv",
               "Calibration of out-of-fold probabilities, pooled and per fold")
    fold_paired = cv.fold_paired_differences(test_metrics, sorted(splits), pairs)
    fold_paired.to_csv(cv_dir / "fold_paired_differences.csv")
    save_table(fold_paired.xs("not_low", level="view"), cv_dir / "fold_paired_differences_not_low.csv", "Per-fold paired differences (not_low)")

    if "within_0_30" in args.targets:
        early_results, early_bootstraps = cv.pooled_early_alarms(data, pooled, alarm_simulation.ALARM_MODELS)
        if not early_results.empty:
            early_results.to_csv(cv_dir / "alarm_early_detection.csv", index=False)
            save_table(alarm_simulation.early_summary(early_results), cv_dir / "alarm_early_summary.csv",
                       "Early-warning alarms, fold-specific thresholds, pooled (95% CIs)")
            save_table(alarm_simulation.paired_early_differences(early_results, early_bootstraps), cv_dir / "alarm_early_paired_differences.csv",
                       "Paired early-warning differences (70 %, every_reading)")
            save_table(cv.primary_endpoints(test_metrics, bootstraps, early_results, early_bootstraps), cv_dir / "primary_endpoints.csv",
                       "Primary endpoints (docs/analysis_plan_paper.md, Section 7)")
        snooze_results, snooze_bootstraps = cv.pooled_early_alarms(data, pooled, alarm_simulation.ALARM_MODELS, rule_name=SNOOZE_RULE)
        if not snooze_results.empty:
            snooze_results.to_csv(cv_dir / f"alarm_early_detection_{SNOOZE_RULE}.csv", index=False)
            save_table(alarm_simulation.early_summary(snooze_results), cv_dir / f"alarm_early_summary_{SNOOZE_RULE}.csv",
                       f"Early-warning alarms under {SNOOZE_RULE}, fold-specific thresholds, pooled (95% CIs)")
            save_table(alarm_simulation.paired_early_differences(snooze_results, snooze_bootstraps, primary=(SNOOZE_TARGET, SNOOZE_RULE)),
                       cv_dir / f"alarm_early_paired_differences_{SNOOZE_RULE}.csv",
                       f"Paired early-warning differences ({100 * SNOOZE_TARGET:.0f} %, {SNOOZE_RULE})")
    save_figures(pooled, cv_dir, args.targets)
    print(f"\nResults in {cv_dir}")


if __name__ == "__main__":
    main()
