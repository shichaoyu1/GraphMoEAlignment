"""Transfer fixed UTSW mixtures and evaluate a separate, pointwise Brier budget."""

import numpy as np
import pandas as pd

from glioma.eval.idea3_mri_mix import score_outer
from glioma.eval.idea3_role_transition import paired_effect
from glioma.eval.idea3_rule_mri_swap import PATIENT_KEYS
from glioma.objectives.idea3_mri_mix import READ_ONLY


CAPS = (0., .01, .02, .05, .10, .20, 1.)
PAIR = ["subject_id", "image_subject_id"]


def bounded_probability(report, fusion, cap):
    """Closest probability to fusion satisfying both possible binary Brier bounds."""
    if not 0 <= cap <= 1:
        raise ValueError("Pointwise Brier cap must be between zero and one")
    if cap == 0:
        return report.copy()
    lower = 1 - np.sqrt((1 - report)**2 + cap)
    upper = np.sqrt(report**2 + cap)
    return np.clip(fusion, lower, upper)


def worst_excess(report, q):
    return np.maximum(q**2 - report**2, (1 - q)**2 - (1 - report)**2)


def transfer_predictions(wide, study):
    """Apply the corresponding coefficients before averaging five projected predictions."""
    predictions = []
    for fold, rows in wide.groupby("fold"):
        fits = [fit for fit in study["fitted_parameters"] if fit["fold"] == fold]
        prior = study["folds"][str(fold)]["train_grade3_prior"]
        predictions.append(score_outer(rows, fits, prior))
    scores = pd.concat(predictions, ignore_index=True)
    keys = [*PAIR, "label", "condition", "budget", "method"]
    grouped = scores.groupby(keys)
    if not grouped.size().eq(5).all():
        raise ValueError("Expected five predictions per external patient, donor, method and budget")
    return grouped[["p3"]].mean().reset_index()


def cap_experiment(wide, repetitions=10_000):
    """Compare two label-free policies on the final deployed probabilities."""
    report = wide.molecular_projected.to_numpy()
    y = wide.label.to_numpy()
    own = wide.condition.eq("own").to_numpy()
    index = pd.MultiIndex.from_frame(wide[PATIENT_KEYS])
    results, pairs = [], []
    for cap in CAPS:
        # Worst possible excess for a fixed weight alpha is alpha/(2-alpha).
        alpha = 2 * cap / (1 + cap)
        for source in (READ_ONLY, "learned_joint"):
            f = wide[source].to_numpy()
            constant = report + alpha * (f - report)
            clipped = bounded_probability(report, f, cap)
            row = dict(cap=cap, source=source, constant_weight=alpha)
            for method, q in (("constant", constant), ("bounded", clipped)):
                maximum = float(worst_excess(report, q).max())
                if maximum > cap + 1e-12:
                    raise ValueError("Pointwise Brier guarantee failed")
                loss = pd.Series((q - y)**2, index=index)
                own_loss = loss[own]
                donor_loss = loss[~own].groupby(level=PATIENT_KEYS).mean()
                row[method] = dict(own=float(own_loss.mean()), swap=float(donor_loss.mean()),
                                   maximum_excess=maximum)
            for name, baseline in (("constant", constant), ("report", report)):
                benefit = (baseline[own] - y[own])**2 - (clipped[own] - y[own])**2
                row[name + "_minus_bounded_own"] = paired_effect(pd.Series(benefit, index=index[own]), repetitions)
            results.append(row)
            pairs.append(wide[[*PATIENT_KEYS, "image_subject_id", "label", "condition"]].assign(
                cap=cap, source=source, report_p3=report, fusion_p3=f, constant_p3=constant, bounded_p3=clipped))
    return results, pd.concat(pairs, ignore_index=True)


def risk_diagnostics(wide):
    """Expand swap excess as a linear term plus nonnegative quadratic cost."""
    rows = []
    for (split, fold), data in wide.groupby(["split", "fold"]):
        swap = data[data.condition.eq("donor")]
        delta = swap[READ_ONLY] - swap.molecular_projected
        disagreement = delta.abs()
        slope = 2 * delta * (swap.molecular_projected - swap.label)
        terms = pd.DataFrame(dict(linear=slope, quadratic=delta**2,
                                  slope_a=slope * (1 - disagreement), slope_b=slope * disagreement))
        terms = terms.groupby(swap.subject_id).mean().mean()
        maximum = np.clip(-terms.linear / terms.quadratic, 0, 1) if terms.quadratic else 1.
        rows.append(dict(split=split, fold=int(fold), **terms.to_dict(),
                         constant_zero_budget_max=float(maximum)))
    return rows
