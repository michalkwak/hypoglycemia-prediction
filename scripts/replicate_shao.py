"""Reproduce Shao et al.'s BiLSTM on CITY and compare it with the paper.

Trains every run that has no saved probabilities yet (finished runs are loaded, interrupted runs resume from their
checkpoint), then writes test metrics, comparison tables and figures to results/shao_replication_seed<N>/.

    python scripts/replicate_shao.py                # the paper's run and the loss-based run
    python scripts/replicate_shao.py --stabilised   # also the stabilised run (about 30-70 min on an RTX 3060)
    python scripts/replicate_shao.py --smoke        # quick end-to-end check, written to results/shao_replication_seed42_smoke/
"""
import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from cgmhypo import bilstm, metrics, settings
from cgmhypo.output import save_figure, save_table
from cgmhypo.paths import results_dir
from cgmhypo.replication import data as rd, evaluation as ev, figures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stabilised", action="store_true", help="also train and evaluate the stabilised run")
    parser.add_argument("--train-only", action="store_true", help="stop after training")
    parser.add_argument("--smoke", action="store_true", help="a few participants, 2 short epochs and 50 bootstrap resamples")
    parser.add_argument("--seed", type=int, default=settings.SEED, help=f"seed of every random choice (default {settings.SEED})")
    args = parser.parse_args()
    settings.SEED = args.seed

    runs = {**rd.RUNS, **(rd.STABILISED_RUNS if args.stabilised else {})}
    if args.smoke:
        runs = {name: replace(config, max_epochs=2, max_steps_per_epoch=200) for name, config in runs.items()}
        metrics.N_BOOTSTRAP = 50
    out = results_dir(rd.EXPERIMENT, args.smoke)

    data = rd.load(args.smoke)
    print(data.cleaning_summary.to_string(), data.describe(), sep="\n")
    data.participants[["PtID", "split"]].to_csv(out / "split.csv", index=False)
    save_table(rd.data_characteristics(data), out / "data_characteristics.csv", "Data set characteristics")

    histories, window_data = {}, None
    for run_name, config in runs.items():
        run_dir = out / run_name
        if all((run_dir / f"probabilities_{split}.npy").exists() for split in ["dev", "test"]):
            histories[run_name] = pd.read_csv(run_dir / "history.csv")
            continue
        if window_data is None:
            device = bilstm.default_device()
            print(f"Training on {device}")
            train_patients = data.participants.loc[data.participants["split"] == "train", "PtID"]
            window_data = bilstm.WindowData(data.readings, data.samples["end_index"].to_numpy(), data.samples,
                                            data.samples["split"] == "train", train_patients, rd.INPUT_LENGTH, device)
            ids = {split: window_data.ids(data.rows(split)) for split in ["train", "dev", "test"]}
            labels = window_data.labels(data.samples["label"])
        model, histories[run_name] = bilstm.train(run_dir, window_data, labels, ids["train"], ids["dev"], config)
        for split in ["dev", "test"]:
            np.save(run_dir / f"probabilities_{split}.npy", bilstm.predict_proba(model, window_data, ids[split]))
    dev_majority = (data.samples.loc[data.samples["split"] == "dev", "label"] == 0).mean()
    print(f"\nPredicting 'non-hypoglycaemic' for every development sample gives accuracy {dev_majority:.4f}")
    save_table(bilstm.training_summary(histories), out / "training_summary.csv", "Training")
    if args.train_only:
        return

    tables = ev.evaluation_tables(data, out, runs)
    models = [*runs, rd.REFERENCE]
    per_model = {name: ev.model_metrics(tables, out, name) for name in models}
    test_metrics = pd.concat([table for table, _ in per_model.values()], ignore_index=True)
    bootstrap_aucs = {name: bootstrap for name, (_, bootstrap) in per_model.items()}
    test_metrics.to_csv(out / "test_metrics.csv", index=False)

    save_table(ev.auc_comparison(test_metrics, models), out / "auc_comparison_with_shao.csv", "AUC (%) compared with Shao et al.")
    save_table(ev.paired_differences(test_metrics, bootstrap_aucs, models), out / "paired_auc_differences.csv",
               f"AUC difference against {rd.PAPER_RUN} (percentage points)")
    save_table(ev.specificity_comparison(test_metrics, models), out / "specificity_comparison_with_shao.csv",
               "Specificity at fixed sensitivity (%)")
    save_table(ev.precision_table(tables, models), out / "precision_and_false_positives.csv", "Precision and false positives")

    save_figure(figures.training_curves(histories), out / "training_curves.png")
    save_figure(figures.training_diagnostics(histories, runs), out / "training_diagnostics.png")
    save_figure(figures.roc_test(tables, test_metrics, models, runs), out / "roc_test.png")
    print(f"\nResults in {out}")


if __name__ == "__main__":
    main()
