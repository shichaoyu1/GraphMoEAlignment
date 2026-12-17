"""Paired estimates for all 16 fixed MRI subsets and equal-weight sequence budgets."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from glioma.eval.idea3_role_transition import _paired_effects
from glioma.eval.idea3_rule_mri_swap import PATIENT_KEYS, patient_results
from glioma.eval.idea3_sequence import BY_COST, NAMES
from glioma.eval.idea3_sequence_external import shifted

PROBS = [f"p_mask{i}" for i in range(16)]


def offsets_from_utsw(oof):
    target = oof.is_grade3.mean()
    return {name: brentq(lambda b: shifted(oof[col], b).mean() - target, -40., 40.)
            for name, col in zip(NAMES, PROBS)}


def average_fits(checkpoints, rows, fits, fold):
    """One complete Cartesian product per fit. Average probabilities before scoring."""
    ids = [r["subject_id"] for r in rows]
    keys = ["subject_id", "image_subject_id"]
    expected = pd.MultiIndex.from_product([fits, ids, ids], names=["checkpoint", *keys])
    indexed = checkpoints.set_index(["checkpoint", *keys])
    if not indexed.index.is_unique or len(indexed) != len(expected) or not expected.isin(indexed.index).all():
        raise ValueError("Incomplete or duplicate checkpoint/recipient/donor grid")
    wide = indexed.groupby(level=keys)[PROBS + ["raw_p4", "p4"]].mean().reset_index()
    wide["fold"] = fold
    wide["label"] = wide.subject_id.map({r["subject_id"]: r["label"] for r in rows})
    wide["reference_grade"] = wide.label + 2
    return wide


def score(wide, offsets=None):
    pairs = wide.melt(id_vars=[c for c in wide if c not in PROBS], value_vars=PROBS,
                      var_name="model", value_name="p3")
    pairs["model"] = pairs.model.map(dict(zip(PROBS, NAMES)))
    if offsets is not None:
        pairs["p3"] = shifted(pairs.p3, pairs.model.map(offsets))
    pairs["p2"] = 1. - pairs.p3 - pairs.p4
    return patient_results(pairs)


def summarize(patients, repetitions):
    def matrix(column):
        return patients.pivot(index=PATIENT_KEYS, columns="model", values=column)[NAMES]

    own = matrix("own_brier")
    advantage = matrix("own_advantage")
    grade = matrix("reference_grade").report
    donors = matrix("n_donors")
    if (donors.min(axis=1) != donors.max(axis=1)).any() or advantage.report.abs().max() > 1e-6:
        raise ValueError("Unequal donor pools or nonconstant report-only prediction")

    # Average per-patient losses over masks, never the probabilities of different masks.
    budgets = [f"budget_{k}" for k in range(5)]
    for table in (own, advantage):
        for budget, masks in zip(budgets, BY_COST):
            table[budget] = table.iloc[:, list(masks)].mean(axis=1)
    effects = {}
    for name in own:
        effects[name] = {
            "own": own[name], "matching": advantage[name],
            "report_minus_own": own.report - own[name],
            "own_minus_full": own[name] - own[NAMES[15]],
            "full_minus_matching": advantage[NAMES[15]] - advantage[name],
        }
    for left, right in zip(budgets, budgets[1:]):
        effects[right]["brier_gain_vs_previous"] = own[left] - own[right]
        effects[right]["matching_gain_vs_previous"] = advantage[right] - advantage[left]
    estimates = _paired_effects(pd.DataFrame({(name, key): v for name, group in effects.items()
                                              for key, v in group.items()}), repetitions, 2026)

    def stats(name):
        result = {key: {k: estimates[name, key][k] for k in ("estimate", "ci95")} for key in effects[name]}
        result["donor_brier"] = float((own[name] + advantage[name]).mean())
        result["positive"] = int((advantage[name] > 1e-10).sum())
        result["by_grade"] = {str(g): dict(n=int((grade == g).sum()),
                                           own=float(own.loc[grade == g, name].mean()),
                                           matching=float(advantage.loc[grade == g, name].mean()))
                              for g in sorted(grade.unique())}
        return result

    return dict(n=len(own), directed_swaps=int(donors.report.sum()),
                subsets={name: stats(name) for name in NAMES},
                budgets={str(k): stats(name) for k, name in enumerate(budgets)})


def analyze(wide, rows, offsets, repetitions):
    scopes = {"all": wide}
    if "tss" in rows[0]:
        sites = {r["subject_id"]: r["tss"] for r in rows}
        left = wide.subject_id.map(sites)
        right = wide.image_subject_id.map(sites)
        counts = pd.Series(sites).value_counts()
        keep = left.eq(right) & left.isin(counts[counts > 1].index)
        scopes["within_site"] = wide.loc[keep].assign(fold=left[keep])
        excluded = "TCGA-DU-8164"
        scopes["without_DU_8164"] = wide[wide.subject_id.ne(excluded) & wide.image_subject_id.ne(excluded)]
    reports, frames = {}, []
    modes = {"raw": None}
    if offsets is not None:
        modes["utsw_calibrated"] = offsets
    for scope, selected in scopes.items():
        reports[scope] = {}
        for mode, calibration in modes.items():
            _, patients = score(selected, calibration)
            reports[scope][mode] = summarize(patients, repetitions)
            frames.append(patients.assign(scope=scope, mode=mode))
    return reports, pd.concat(frames, ignore_index=True)
