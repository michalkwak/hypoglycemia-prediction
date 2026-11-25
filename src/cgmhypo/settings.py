"""Run-wide settings.

SEED drives every random choice of a run: the participant split, the cross-validation folds, BiLSTM initialisation
and batch order, the tree ensembles, and the bootstrap resamples. Modules read it when they run, not when they are
imported, so a script sets it once from its --seed option before doing anything else.

Every experiment uses seed 42: the exploratory runs (archived in archive/exploration_seed42/), the thesis experiment
and the paper (docs/analysis_plan_thesis.md, docs/analysis_plan_paper.md).
"""
SEED = 42


def seed(value=None):
    """`value` if given, else the run's seed."""
    return SEED if value is None else value
