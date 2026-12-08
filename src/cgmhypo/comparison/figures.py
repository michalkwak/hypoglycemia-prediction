"""Figures for the model comparison."""
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from sklearn.metrics import precision_recall_curve

from ..alarms import ALARM_RULES
from ..plotting import CATEGORICAL, GRID, INK, MUTED_INK, apply_style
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


MAX_CURVE_POINTS = 2000   # curves over millions of prediction times are thinned for plotting


def _thin(*arrays, n=MAX_CURVE_POINTS):
    keep = np.unique(np.linspace(0, len(arrays[0]) - 1, min(n, len(arrays[0]))).astype(int))
    return [a[keep] for a in arrays]


def precision_recall(results_dir, tables, metrics):
    test_mask = view_mask(tables["test"], "not_low")
    scores = {model: score[test_mask] for model in MODELS
              if (score := model_scores(results_dir, tables, model, ALARM_TARGET, "test")) is not None}
    positive = (tables["test"][f"{ALARM_TARGET}_class"].to_numpy() >= 1)[test_mask]
    return precision_recall_curves(scores, positive, metrics, ALARM_TARGET, "not_low")


def precision_recall_curves(scores, positive, metrics, target, view, title=None):
    """Precision-recall curves of the given scores (dict model -> score, aligned with `positive`), with each model's
    90 % development-threshold operating point from `metrics`."""
    apply_style()
    indexed = metrics.set_index(["model", "target", "view"])
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    for i, (model, score) in enumerate(scores.items()):
        color = CATEGORICAL[i % len(CATEGORICAL)]
        precision, recall, _ = precision_recall_curve(positive, score)
        recall, precision = _thin(recall, precision)
        r = indexed.loc[(model, target, view)]
        ax.plot(recall, precision, color=color, linewidth=2, linestyle="--" if MODEL_SPECS[model].family == "reference" else "-",
                label=f"{MODEL_LABELS[model]} (AP {100 * r['average_precision']:.1f})")
        ax.plot(r["sens90_sensitivity"], r["sens90_precision"], linestyle="none", marker="o", markersize=8,
                color=color, markeredgecolor="white", markeredgewidth=1.5)
    ax.axhline(positive.mean(), color=MUTED_INK, linewidth=1, linestyle=":", label=f"prevalence ({100 * positive.mean():.1f}%)")
    ax.set_xlabel("Sensitivity (recall)")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title or f"Precision-recall, {target}, view {view} (dots: 90% dev threshold)", loc="left")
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
    mask = view_mask(tables["test"], view)
    probabilities = {MODEL_LABELS[name]: p[mask] for name in models
                     if MODEL_SPECS[name].probabilistic and (p := model_scores(results_dir, tables, name, target, "test")) is not None}
    return calibration_curves(probabilities, positives(tables["test"], target)[mask], f"Calibration, {target}, view {view} ({n_bins} quantile bins)", n_bins)


def _calibration_curve(ax, p, y, color, label, n_bins):
    bins = np.minimum(np.searchsorted(np.quantile(p, np.linspace(0, 1, n_bins + 1)[1:-1]), p, side="right"), n_bins - 1)
    counts = np.bincount(bins, minlength=n_bins)
    keep = counts > 0
    predicted = np.bincount(bins, weights=p, minlength=n_bins)[keep] / counts[keep]
    observed = np.bincount(bins, weights=y, minlength=n_bins)[keep] / counts[keep]
    ax.plot(predicted, np.maximum(observed, 1e-5), color=color, linewidth=2, marker="o", markersize=4, label=label)


def _calibration_axes(ax):
    ax.plot([1e-5, 1], [1e-5, 1], color=MUTED_INK, linewidth=1, linestyle=":", label="perfect calibration")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-5, 1)
    ax.set_ylim(1e-5, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed rate")
    ax.legend(fontsize=8)


def calibration_curves(probabilities, positive, title, n_bins=20):
    """Calibration curves of several predictions (dict label -> probabilities, aligned with `positive`)."""
    apply_style()
    fig, ax = plt.subplots(figsize=(6, 5.5), constrained_layout=True)
    for i, (label, p) in enumerate(probabilities.items()):
        _calibration_curve(ax, p, positive, CATEGORICAL[i % len(CATEGORICAL)], label, n_bins)
    _calibration_axes(ax)
    ax.set_title(title, loc="left")
    return fig


def calibration_by_fold(panels, positive, fold, title, n_bins=20):
    """One panel per model (dict label -> out-of-fold probabilities): a calibration curve per fold."""
    apply_style()
    folds = np.unique(fold)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 5), constrained_layout=True, squeeze=False)
    for ax, (label, p) in zip(axes[0], panels.items()):
        for i, k in enumerate(folds):
            in_fold = fold == k
            _calibration_curve(ax, p[in_fold], positive[in_fold], CATEGORICAL[i % len(CATEGORICAL)], f"fold {k}", n_bins)
        _calibration_axes(ax)
        ax.set_title(label, loc="left")
    fig.suptitle(title, x=0.01, ha="left", color=INK)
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


ENDPOINT_AXES = {"E1": "Difference in AP, within_0_30, not_low (percentage points)",
                 "E2": "Difference in false alarms per patient-day (70 % detected >= 15 min ahead)"}


def _two_lines(comparison):
    return comparison.replace(" - ", "\nminus ")


def primary_endpoints(table):
    """The primary comparisons against their equivalence margins: 95 % CI (thick), Bonferroni 99 % CI (thin),
    margin (shaded) and the decision. `table` is cross_validation.primary_endpoints' output (or its CSV)."""
    apply_style()
    table = table[table["difference"].notna()]
    endpoints = [e for e in ENDPOINT_AXES if e in table.index.get_level_values("endpoint")]
    comparisons = list(dict.fromkeys(table.index.get_level_values("comparison")))
    fig, axes = plt.subplots(1, len(endpoints), figsize=(6.5 * len(endpoints), 0.9 * len(comparisons) + 1.6), constrained_layout=True,
                             sharey=True, squeeze=False)
    positions = dict(zip(comparisons, np.arange(len(comparisons))[::-1]))
    for ax, endpoint in zip(axes[0], endpoints):
        rows = table.xs(endpoint, level="endpoint")
        margin = rows["margin"].iloc[0]
        ax.axvspan(-margin, margin, color=GRID, label=f"equivalence margin (±{margin:g})")
        ax.axvline(0, color=MUTED_INK, linewidth=1)
        for comparison, r in rows.iterrows():
            y = positions[comparison]
            ax.hlines(y, r["99% CI low"], r["99% CI high"], color=CATEGORICAL[0], linewidth=1.2)
            ax.hlines(y, r["95% CI low"], r["95% CI high"], color=CATEGORICAL[0], linewidth=4)
            ax.plot(r["difference"], y, marker="o", markersize=8, color=CATEGORICAL[0], markeredgecolor=INK)
            ax.annotate(r["decision (95% CI)"], xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
        ax.set_xlabel(ENDPOINT_AXES[endpoint])
        ax.set_title(endpoint, loc="left")
        ax.legend(fontsize=8, loc="lower left")
    axes[0, 0].set_yticks(list(positions.values()), [_two_lines(c) for c in positions])
    axes[0, 0].set_ylim(-0.7, len(comparisons) - 0.3)
    fig.suptitle("Primary comparisons: first minus second model (thick: 95% CI, thin: 99% CI)", x=0.01, ha="left", color=INK)
    return fig


def paired_differences(table, title):
    """Paired AUC and AP differences with 95 % CIs, one row per comparison and one colour per target. `table` is
    evaluation.paired_differences' output for one view, indexed by comparison, target and metric."""
    apply_style()
    comparisons = list(dict.fromkeys(table.index.get_level_values("comparison")))
    targets = list(dict.fromkeys(table.index.get_level_values("target")))
    colors = dict(zip(targets, CATEGORICAL))
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.75 * len(comparisons) + 1.6), constrained_layout=True, sharey=True)
    positions = dict(zip(comparisons, np.arange(len(comparisons))[::-1]))
    offsets = dict(zip(targets, np.linspace(0.25, -0.25, len(targets))))
    for ax, metric in zip(axes, ["AUC", "AP"]):
        ax.axvline(0, color=MUTED_INK, linewidth=1)
        rows = table.xs(metric, level="metric")
        for (comparison, target), r in rows.iterrows():
            y = positions[comparison] + offsets[target]
            ax.hlines(y, r["95% CI low"], r["95% CI high"], color=colors[target], linewidth=2)
            ax.plot(r["difference"], y, marker="o", markersize=5, color=colors[target], linestyle="none",
                    label=target if comparison == comparisons[0] else None)
        ax.set_xlabel(f"Difference in {metric} (percentage points)")
        ax.set_title(metric, loc="left")
    axes[0].set_yticks(list(positions.values()), [_two_lines(c) for c in positions], fontsize=8)
    axes[1].legend(fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    return fig


def early_alarm_burden(early_results, rule=EARLY_PRIMARY[1], title=None):
    """False alarms per patient-day with 95 % CIs for every model at each early-detection target (log scale)."""
    apply_style()
    rows = early_results[(early_results["alarm rule"] == rule) & early_results["target reached on dev"].astype(bool)]
    models = list(dict.fromkeys(rows["model"]))
    targets = sorted(rows["early detection target"].unique())
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(models) + 1.6), constrained_layout=True)
    positions = dict(zip(models, np.arange(len(models))[::-1]))
    offsets = dict(zip(targets, np.linspace(0.2, -0.2, len(targets))))
    for i, target in enumerate(targets):
        for _, r in rows[rows["early detection target"] == target].iterrows():
            y = positions[r["model"]] + offsets[target]
            ax.hlines(y, r["false_alarms_per_day_low"], r["false_alarms_per_day_high"], color=CATEGORICAL[i], linewidth=2)
            ax.plot(r["false_alarms_per_day"], y, marker="o", markersize=6, color=CATEGORICAL[i], linestyle="none",
                    label=f"{100 * target:.0f} % detected >= 15 min ahead" if r["model"] == models[0] else None)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_yticks(list(positions.values()), list(positions))
    ax.set_xlabel("False alarms per patient-day")
    ax.set_title(title or f"Alarm burden at each early-detection target\nrule {rule}, 95% CIs", loc="left")
    ax.legend(fontsize=8)
    return fig
