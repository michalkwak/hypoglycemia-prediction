"""Figures for the model comparison."""
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from sklearn.metrics import precision_recall_curve

from ..alarms import ALARM_RULES
from ..plotting import CATEGORICAL, INK, MUTED_INK, apply_style
from .alarm_simulation import EARLY_PRIMARY, EPISODE_TARGET_SENSITIVITY
from .data import ALARM_TARGET, DAVE_WINDOWS, TARGETS
from .evaluation import MODEL_LABELS, VIEWS, model_scores, positives, view_mask
from .models import CORE_MODELS as MODELS, FAMILY_LABELS, FEATURE_SETS, MODELS as MODEL_SPECS

MODEL_COLORS = {"bilstm": "#2a78d6", "random_forest": "#eb6834", "last_reading": "#1baf7a"}   # categorical slots 1-3
FAMILY_COLORS = {"logistic": "#eda100", "random_forest": "#eb6834", "xgboost": "#e87ba4", "bilstm": "#2a78d6", "reference": "#1baf7a"}
FEATURE_MARKERS = {"dave": "o", "dave_context": "s", "raw_context": "^", None: "D"}
TARGET_COLORS = dict(zip(TARGETS, CATEGORICAL))
POLICY_COLORS = dict(zip(ALARM_RULES, ["#b3abee", "#8a7de3", "#6250d6", "#3d2f9e"]))   # one hue, light to dark = stricter


def bilstm_training(histories):
    apply_style()
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for target, history in histories.items():
        ax.plot(history["epoch"], history["val_loss"], color=TARGET_COLORS[target], linewidth=2, marker="o", markersize=4, label=target)
        best = history[history["best"]]
        ax.plot(best["epoch"], best["val_loss"], linestyle="none", marker="o", markersize=10, markerfacecolor="none", markeredgecolor=INK)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Development loss")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title("BiLSTM development loss per target (circled: best epoch)", loc="left")
    ax.legend(fontsize=8)
    return fig


def windows_auc_ap(metrics):
    """AUC and AP for Dave et al.'s interval windows, per view, with patient-bootstrap CIs."""
    apply_style()
    indexed = metrics.set_index(["model", "target", "view"])
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True, sharex=True)
    positions = np.arange(len(DAVE_WINDOWS))
    for column, view in enumerate(VIEWS):
        for row, (metric, label) in enumerate([("auc", "AUC"), ("average_precision", "Average precision")]):
            ax = axes[row, column]
            for i, model in enumerate(MODELS):
                keys = [(model, target, view) for target in DAVE_WINDOWS]
                if not all(key in indexed.index for key in keys):
                    continue
                values = np.array([indexed.loc[key, metric] for key in keys])
                low = np.array([indexed.loc[key, f"{metric}_bootstrap_low"] for key in keys])
                high = np.array([indexed.loc[key, f"{metric}_bootstrap_high"] for key in keys])
                ax.errorbar(positions + (i - 1) * 0.08, values, yerr=[values - low, high - values], color=MODEL_COLORS[model],
                            linewidth=2, marker="o", markersize=5, capsize=3, label=MODEL_LABELS[model])
            ax.set_xticks(positions, ["0-15", "15-30", "30-45", "45-60"])
            ax.set_title(f"{label}, view: {view}", loc="left")
            if row == 1:
                ax.set_xlabel("Prediction window (min ahead)")
    if not axes[0, 0].lines:   # no model was trained for all of Dave et al.'s windows
        plt.close(fig)
        return None
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Dave et al.'s interval windows on CITY test participants (patient-bootstrap 95% CIs)", x=0.01, ha="left", color=INK)
    return fig


def precision_recall(results_dir, tables, metrics):
    apply_style()
    indexed = metrics.set_index(["model", "target", "view"])
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    test_mask = view_mask(tables["test"], "not_low")
    test_positive = (tables["test"][f"{ALARM_TARGET}_class"].to_numpy() >= 1)[test_mask]
    for model in MODELS:
        score = model_scores(results_dir, tables, model, ALARM_TARGET, "test")
        if score is None:
            continue
        precision, recall, _ = precision_recall_curve(test_positive, score[test_mask])
        r = indexed.loc[(model, ALARM_TARGET, "not_low")]
        ax.plot(recall, precision, color=MODEL_COLORS[model], linewidth=2, label=f"{MODEL_LABELS[model]} (AP {100 * r['average_precision']:.1f})")
        ax.plot(r["sens90_sensitivity"], r["sens90_precision"], linestyle="none", marker="o", markersize=8,
                color=MODEL_COLORS[model], markeredgecolor="white", markeredgewidth=1.5)
    ax.axhline(test_positive.mean(), color=MUTED_INK, linewidth=1, linestyle=":", label=f"prevalence ({100 * test_positive.mean():.1f}%)")
    ax.set_xlabel("Sensitivity (recall)")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"Precision-recall, {ALARM_TARGET}, view not_low (dots: 90% dev threshold)", loc="left")
    ax.legend(fontsize=8, loc="upper right")
    return fig


def alarm_rules(alarm_results, alarm_curves):
    """False alarms per patient-day against episode detection on the test participants, per model and rule."""
    plotted = list(dict.fromkeys(alarm_curves["model"]))
    if not plotted:
        return None
    apply_style()
    chosen_points = alarm_results.set_index(["model", "alarm rule"])
    fig, axes = plt.subplots(1, len(plotted), figsize=(4.2 * len(plotted), 4.2), constrained_layout=True, sharey=True, squeeze=False)
    for ax, model in zip(axes[0], plotted):
        for policy in ALARM_RULES:
            curve = alarm_curves[(alarm_curves["model"] == model) & (alarm_curves["policy"] == policy)].sort_values("episode_sensitivity")
            ax.plot(100 * curve["episode_sensitivity"], curve["false_alarms_per_day"], color=POLICY_COLORS[policy], linewidth=2, label=policy)
            chosen = chosen_points.loc[(MODEL_LABELS[model], policy)]
            ax.plot(100 * chosen["episode_sensitivity"], chosen["false_alarms_per_day"], linestyle="none", marker="o", markersize=7,
                    color=POLICY_COLORS[policy], markeredgecolor=INK, markeredgewidth=1)
        ax.axvline(100 * EPISODE_TARGET_SENSITIVITY, color=MUTED_INK, linewidth=1, linestyle=":")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.set_xlim(50, 100)
        ax.set_xlabel("Test episodes detected 5-30 min ahead (%)")
        ax.set_title(MODEL_LABELS[model], loc="left")
    visible = alarm_curves.loc[alarm_curves["episode_sensitivity"] >= 0.5, "false_alarms_per_day"]
    axes[0, 0].set_ylim(max(visible[visible > 0].min() / 1.5, 1e-3), visible.max() * 1.5)
    axes[0, 0].set_ylabel("False alarms per patient-day")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Alarm rules on test participants (dots: threshold set for 90% episode detection on dev)", x=0.01, ha="left", color=INK)
    return fig


def model_grid(metrics, target, view):
    """AUC and AP with patient-bootstrap CIs for every model: colour = model family, marker = input representation."""
    apply_style()
    indexed = metrics.set_index(["model", "target", "view"])
    names = [name for name in MODEL_SPECS if (name, target, view) in indexed.index]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(names) + 1.4), constrained_layout=True, sharey=True)
    positions = np.arange(len(names))[::-1]
    for ax, (metric, label) in zip(axes, [("auc", "AUC"), ("average_precision", "Average precision")]):
        for y, name in zip(positions, names):
            spec, r = MODEL_SPECS[name], indexed.loc[(name, target, view)]
            ax.errorbar(100 * r[metric], y, xerr=[[100 * (r[metric] - r[f"{metric}_bootstrap_low"])], [100 * (r[f"{metric}_bootstrap_high"] - r[metric])]],
                        color=FAMILY_COLORS[spec.family], marker=FEATURE_MARKERS[spec.features], markersize=7, capsize=3, linewidth=2)
        ax.set_xlabel(f"{label} (%)")
        ax.set_title(label, loc="left")
    axes[0].set_yticks(positions, [MODEL_LABELS[name] for name in names])
    handles = [plt.Line2D([], [], color=color, linewidth=2, label=FAMILY_LABELS.get(family, "Reference")) for family, color in FAMILY_COLORS.items()]
    handles += [plt.Line2D([], [], color=MUTED_INK, linestyle="none", marker=FEATURE_MARKERS[f], label=FEATURE_SETS[f]) for f in FEATURE_SETS]
    axes[1].legend(handles=handles, fontsize=8, loc="lower left")
    fig.suptitle(f"All models, {target}, view {view} (patient-bootstrap 95% CIs)", x=0.01, ha="left", color=INK)
    return fig


def calibration(results_dir, tables, models, target, view="all", n_bins=20):
    """Mean predicted probability against the observed rate in quantile bins of the prediction (log scales)."""
    apply_style()
    mask = view_mask(tables["test"], view)
    y = positives(tables["test"], target)[mask]
    fig, ax = plt.subplots(figsize=(6, 5.5), constrained_layout=True)
    plotted = 0
    for name in models:
        p = model_scores(results_dir, tables, name, target, "test")
        if p is None or not MODEL_SPECS[name].probabilistic:
            continue
        p = p[mask]
        bins = np.minimum(np.searchsorted(np.quantile(p, np.linspace(0, 1, n_bins + 1)[1:-1]), p, side="right"), n_bins - 1)
        counts = np.bincount(bins, minlength=n_bins)
        keep = counts > 0
        predicted = np.bincount(bins, weights=p, minlength=n_bins)[keep] / counts[keep]
        observed = np.bincount(bins, weights=y, minlength=n_bins)[keep] / counts[keep]
        ax.plot(predicted, np.maximum(observed, 1e-5), color=CATEGORICAL[plotted % len(CATEGORICAL)], linewidth=2, marker="o", markersize=4, label=MODEL_LABELS[name])
        plotted += 1
    ax.plot([1e-5, 1], [1e-5, 1], color=MUTED_INK, linewidth=1, linestyle=":", label="perfect calibration")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-5, 1)
    ax.set_ylim(1e-5, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed rate")
    ax.set_title(f"Calibration, {target}, view {view} ({n_bins} quantile bins)", loc="left")
    ax.legend(fontsize=8)
    return fig


def early_detection(alarm_curves, early_results, rule=EARLY_PRIMARY[1]):
    """False alarms per patient-day against episodes detected at least 15 min ahead on the test participants, for
    one alarm rule. Dots: thresholds set on the development participants for each early-detection target."""
    apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    for i, model in enumerate(dict.fromkeys(alarm_curves["model"])):
        color = CATEGORICAL[i % len(CATEGORICAL)]
        curve = alarm_curves[(alarm_curves["model"] == model) & (alarm_curves["policy"] == rule)].sort_values("detected_15_min_ahead")
        ax.plot(100 * curve["detected_15_min_ahead"], curve["false_alarms_per_day"], color=color, linewidth=2, label=MODEL_LABELS[model])
        chosen = early_results[(early_results["model"] == MODEL_LABELS[model]) & (early_results["alarm rule"] == rule)
                               & early_results["target reached on dev"].astype(bool)]
        ax.plot(100 * chosen["detected_15_min_ahead"], chosen["false_alarms_per_day"], linestyle="none", marker="o", markersize=7,
                color=color, markeredgecolor=INK, markeredgewidth=1)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_xlim(0, 100)
    ax.set_xlabel("Test episodes detected at least 15 min ahead (%)")
    ax.set_ylabel("False alarms per patient-day")
    ax.set_title(f"Early warning vs. false alarms, rule {rule} (dots: 50/70/90 % dev targets)", loc="left")
    ax.legend(fontsize=8)
    return fig


def cv_folds(metrics, target, view, folds):
    """Per-fold AUC and AP (small dots) and the pooled value with its participant-bootstrap CI, for every model."""
    apply_style()
    indexed = metrics.set_index(["model", "target", "view"])
    names = [name for name in MODEL_SPECS if (name, target, view) in indexed.index]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(names) + 1.4), constrained_layout=True, sharey=True)
    positions = np.arange(len(names))[::-1]
    for ax, (metric, label) in zip(axes, [("auc", "AUC"), ("average_precision", "Average precision")]):
        for y, name in zip(positions, names):
            spec, r = MODEL_SPECS[name], indexed.loc[(name, target, view)]
            color = FAMILY_COLORS[spec.family]
            ax.plot([100 * r[f"fold{k}_{metric}"] for k in folds], [y] * len(folds), linestyle="none", marker="o", markersize=4,
                    color=color, alpha=0.45)
            ax.errorbar(100 * r[metric], y, xerr=[[100 * (r[metric] - r[f"{metric}_bootstrap_low"])], [100 * (r[f"{metric}_bootstrap_high"] - r[metric])]],
                        color=color, marker=FEATURE_MARKERS[spec.features], markersize=8, capsize=3, linewidth=2, markeredgecolor=INK)
        ax.set_xlabel(f"{label} (%)")
        ax.set_title(label, loc="left")
    axes[0].set_yticks(positions, [MODEL_LABELS[name] for name in names])
    fig.suptitle(f"Cross-validation, {target}, view {view}: per-fold values (dots) and pooled with 95% CI", x=0.01, ha="left", color=INK)
    return fig
