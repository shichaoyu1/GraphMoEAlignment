"""Locked UTSW calibration and external paired comparisons, without target fitting."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

from glioma.eval.idea3_role_transition import paired_effect
from glioma.eval.idea3_rule_mri_swap import patient_results, VIOLATION_TOLERANCE

FIXED = {"report": 0, "t2": 4, "t2_flair": 12, "full": 15}
METHODS = (*FIXED, "adaptive")
KEYS = ["subject_id", "image_subject_id", "model"]


def shifted(q, offset):
    return expit(logit(np.clip(q, 1e-7, 1 - 1e-7)) + offset)


def calibration(oof):
    """Fit one logit intercept per method, only on UTSW out-of-fold predictions."""
    q = oof[[f"p_mask{i}" for i in range(16)]].to_numpy()
    masks = {**FIXED, "adaptive": oof.adaptive_mask.to_numpy()}
    target = oof.is_grade3.mean()
    offsets = {}
    for name, mask in masks.items():
        p = q[np.arange(len(q)), mask]
        offsets[name] = brentq(lambda b: shifted(p, b).mean() - target, -40., 40.)
    return offsets


def ensemble(checkpoints, rows, folds):
    ids = [r["subject_id"] for r in rows]
    expected = pd.MultiIndex.from_product([ids, ids, METHODS, folds], names=KEYS+["checkpoint"])
    indexed = checkpoints.set_index(KEYS+["checkpoint"])
    if not indexed.index.is_unique or len(indexed) != len(expected) or not expected.isin(indexed.index).all():
        raise ValueError("Expected exactly one prediction per recipient, donor, method and checkpoint")
    data = checkpoints.groupby(KEYS).agg(p3=("p3", "mean"), raw_p4=("raw_p4", "mean"),
                                         p4=("p4", "mean"), seen=("mask", lambda x: int(np.bitwise_or.reduce(x))))
    data = data.reset_index()
    data["sequence_count"] = data.seen.map(lambda i: bin(i).count("1"))
    data["p2"] = 1. - data.p3 - data.p4
    data["label"] = data.subject_id.map({r["subject_id"]: r["label"] for r in rows})
    data["reference_grade"] = data.label + 2
    data["fold"] = "external"
    return data


def metrics(frame, repetitions):
    pairs, patients = patient_results(frame)
    own = patients.pivot(index=["fold", "subject_id"], columns="model", values="own_brier")
    match = patients.pivot(index=["fold", "subject_id"], columns="model", values="own_advantage")
    grade = patients.drop_duplicates("subject_id").set_index(["fold", "subject_id"]).reference_grade

    def effect(series):
        result = paired_effect(series, repetitions)
        return {k: result[k] for k in ("n", "estimate", "ci95")}

    models = {}
    for name in METHODS:
        group = patients[patients.model == name]
        models[name] = dict(own=effect(own[name]), donor=float(group.donor_brier.mean()),
                            matching=effect(match[name]),
                            by_grade={str(g): effect(own.loc[grade == g, name]) for g in sorted(grade.unique())})
    if match.report.abs().max() > VIOLATION_TOLERANCE:
        raise ValueError("Report-only risk changed under MRI exchange")
    differences = {a+"_minus_"+b: effect(own[a] - own[b]) for a, b in [
        ("report", "t2_flair"), ("report", "t2"), ("report", "full"), ("t2", "t2_flair"),
        ("t2_flair", "full"), ("t2_flair", "adaptive"), ("full", "adaptive")]}
    differences["matching_full_minus_t2_flair"] = effect(match.full - match.t2_flair)
    return pairs, patients, dict(n=len(own), directed_swaps=int(patients[patients.model == "report"].n_donors.sum()),
                                 models=models, differences=differences)


def analyze(data, rows, offsets, repetitions):
    scopes = {"all": data}
    if "tss" in rows[0]:
        site = {r["subject_id"]: r["tss"] for r in rows}
        left, right = data.subject_id.map(site), data.image_subject_id.map(site)
        eligible = pd.Series(site).value_counts()
        within = data[left.eq(right) & left.isin(eligible[eligible > 1].index)].copy()
        within["fold"] = within.subject_id.map(site)
        scopes["within_site"] = within
        excluded = "TCGA-DU-8164"
        if excluded in site:
            scopes["without_DU_8164"] = data[data.subject_id.ne(excluded) & data.image_subject_id.ne(excluded)]
    results, detailed, individuals = {}, [], []
    for scope, selected in scopes.items():
        results[scope] = {}
        for mode in ("raw", "utsw_calibrated"):
            frame = selected.copy()
            if mode != "raw":
                frame["p3"] = shifted(frame.p3, frame.model.map(offsets))
                frame["p2"] = 1. - frame.p3
            pairs, patients, summary = metrics(frame, repetitions)
            results[scope][mode] = summary
            if scope == "all":
                detailed.append(pairs.assign(mode=mode))
            individuals.append(patients.assign(scope=scope, mode=mode))
    return results, pd.concat(detailed, ignore_index=True), pd.concat(individuals, ignore_index=True)
