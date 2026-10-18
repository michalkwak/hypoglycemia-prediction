"""Figures for the replication: training curves, gradient diagnostics and test ROC curves."""
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatter, MaxNLocator
import pandas as pd
from sklearn.metrics import roc_curve

from ..plotting import INK, MUTED_INK, apply_style
from ..published import SHAO_SPECIFICITY
from .data import PAPER_RUN, REFERENCE
from .evaluation import outcome_and_score

MODEL_COLORS = {   # categorical slots 1-4, fixed per model so colours do not change when runs are added
    PAPER_RUN: "#2a78d6", "early_stop_val_loss": "#eb6834", REFERENCE: "#1baf7a", "stabilised": "#eda100",
}


def training_curves(histories):
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, metric, title in zip(axes, ["loss", "accuracy"], ["Cross-entropy loss", "Accuracy"]):
        for run_name, history in histories.items():
            color = MODEL_COLORS[run_name]
            ax.plot(history["epoch"], history[f"train_{metric}"], color=color, linewidth=1.5, linestyle="--", label=f"{run_name}, training")
            ax.plot(history["epoch"], history[f"val_{metric}"], color=color, linewidth=2, marker="o", markersize=4, label=f"{run_name}, development")
            best = history[history["best"]]
            ax.plot(best["epoch"], best[f"val_{metric}"], linestyle="none", marker="o", markersize=10,
                    markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.2)
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(title, loc="left")
    axes[0].legend(fontsize=8)
    fig.suptitle("Training curves (circled: best development epoch)", x=0.01, ha="left", color=INK)
    return fig


def training_diagnostics(histories, runs):
    """Largest and mean gradient norm before clipping, and the learning rate, per epoch. None if no run logged them."""
    logged = {name: h for name, h in histories.items() if "grad_norm_max" in h and h["grad_norm_max"].notna().any()}
    if not logged:
        return None
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for run_name, history in logged.items():
        color = MODEL_COLORS[run_name]
        axes[0].plot(history["epoch"], history["grad_norm_max"], color=color, linewidth=2, marker="o", markersize=4, label=f"{run_name}, largest")
        axes[0].plot(history["epoch"], history["grad_norm_mean"], color=color, linewidth=1.5, linestyle="--", label=f"{run_name}, mean")
        axes[1].plot(history["epoch"], history["learning_rate"], color=color, linewidth=2, marker="o", markersize=4, label=run_name)
    for clip_value in sorted({runs[name].clip_grad_norm for name in logged if runs[name].clip_grad_norm}):
        axes[0].axhline(clip_value, color=MUTED_INK, linewidth=1, linestyle=":", label=f"clipping threshold ({clip_value:g})")
    axes[0].set_title("Gradient norm before clipping, per epoch", loc="left")
    axes[1].set_title("Learning rate", loc="left")
    for ax in axes:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(LogFormatter())
        ax.yaxis.set_minor_formatter(LogFormatter(labelOnlyBase=False, minor_thresholds=(1, 0.4)))
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(fontsize=8)
    return fig


def roc_test(tables, metrics, models, runs):
    """Zoomed test ROC curves for mild and severe hypoglycaemia, with Shao et al.'s operating points."""
    apply_style()
    indexed = metrics.set_index(["model", "target"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for ax, level in zip(axes, ["mild", "severe"]):
        for model_name in models:
            if (model_name, level) not in indexed.index or pd.isna(indexed.loc[(model_name, level), "auc"]):
                continue
            positive, score = outcome_and_score(tables["test"], level, model_name)
            fpr, tpr, _ = roc_curve(positive, score)
            r = indexed.loc[(model_name, level)]
            ax.plot(fpr, tpr, color=MODEL_COLORS[model_name], linewidth=2, label=f"{model_name} (AUC {100 * r['auc']:.2f})")
            if model_name in runs:
                ax.plot(1 - r["test_threshold_specificity"], r["test_threshold_sensitivity"], linestyle="none", marker="o",
                        markersize=8, color=MODEL_COLORS[model_name], markeredgecolor="white", markeredgewidth=1.5)
        shao_specificity, shao_sensitivity = SHAO_SPECIFICITY[level]
        ax.plot(1 - shao_specificity / 100, shao_sensitivity / 100, linestyle="none", marker="D", markersize=8,
                markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.5, label="Shao et al. operating point (US validation)")
        ax.set_xlim(0, 0.4)
        ax.set_ylim(0.5, 1.0)
        ax.set_xlabel("False positive rate (1 - specificity)")
        ax.set_ylabel("Sensitivity")
        ax.set_title(f"{level.capitalize()} hypoglycaemia, CITY test set (zoomed)", loc="left")
        ax.legend(fontsize=8, loc="lower right")
    return fig
