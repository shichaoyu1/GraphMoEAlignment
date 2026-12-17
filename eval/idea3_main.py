"""Fixed-subset grading under an active rule. The patient is the unit of analysis."""

import numpy as np
import pandas as pd

from glioma.eval.idea3_role_transition import _paired_effects
from glioma.eval.idea3_rule_mri_swap import PAIR_KEYS, PATIENT_KEYS, VIOLATION_TOLERANCE
from glioma.eval.idea3_sequence import BY_COST, NAMES
from glioma.eval.idea3_sequence_external import shifted
from glioma.eval.idea3_sequence_swap import PROBS


TARGET = NAMES[12]
PAIRS = [NAMES[k] for k in BY_COST[2]]
CONTROLS = ("report", "report_lr", "t2", "uniform2", NAMES[15])


def audit_pairs(frame, roster, folds):
    """Require the full directed grid, including its diagonal, for every fold."""
    pools = {}
    for sid in roster:
        pools.setdefault(folds[sid], []).append(sid)
    expected = {(k, i, j) for k, ids in pools.items() for i in ids for j in ids}
    if len(frame) != len(expected) or set(frame[PAIR_KEYS].itertuples(index=False, name=None)) != expected:
        raise ValueError("Missing, duplicate or cross-fold MRI pair")
    labels = frame.subject_id.map({sid: r["label"] for sid, r in roster.items()})
    if not (labels.eq(frame.label) & labels.isin([0, 1]) & (labels + 2).eq(frame.reference_grade)).all():
        raise ValueError("Grade mismatch in active cohort")
    q = frame[PROBS + ["p4", "raw_p4"]].to_numpy()
    if not np.isfinite(q).all() or q.min() < 0 or q.max() > 1:
        raise ValueError("Invalid probability")
    protected = frame.groupby("subject_id")[["raw_p4", "p_mask0"]]
    delta = (protected.max() - protected.min()).max()
    audit = dict(max_p4=float(frame.p4.max()), raw_p4_change=float(delta.raw_p4),
                 report_change=float(delta.p_mask0))
    if max(audit.values()) > VIOLATION_TOLERANCE:
        raise ValueError(f"Rule or report changed during MRI exchange: {audit}")
    return audit


def pair_losses(frame, report_lr, offsets=None):
    """Compute Brier *before* averaging over choices or training seeds."""
    p = frame[PROBS].to_numpy()
    independent = frame.subject_id.map(report_lr).to_numpy()
    if offsets is not None:
        p = shifted(p, np.array([offsets[k] for k in NAMES]))
        independent = shifted(independent, offsets["report_lr"])
    y = frame.label.to_numpy()
    losses = pd.DataFrame((p - y[:, None]) ** 2, columns=NAMES, index=pd.MultiIndex.from_frame(frame[PAIR_KEYS]))
    losses["uniform2"] = losses[PAIRS].mean(axis=1)
    losses["report_lr"] = (independent - y) ** 2
    return losses.sort_index()


def restrictions(index, roster):
    """Return exchange blocks using only observed report inputs, folds and acquisition sites."""
    keys = index.to_frame(index=False)
    keys["block"] = keys.fold.astype(str)
    yield "all", keys
    profiles = {sid: tuple(row["features"][:-1]) for sid, row in roster.items()}
    same = keys.subject_id.map(profiles) == keys.image_subject_id.map(profiles)
    matched = keys[same].copy()
    matched["block"] += "/" + matched.subject_id.map(profiles).astype(str)
    yield "same_report", matched
    if "tss" in next(iter(roster.values())):
        sites = {sid: row["tss"] for sid, row in roster.items()}
        site = keys.subject_id.map(sites)
        keep = site.eq(keys.image_subject_id.map(sites))
        yield "within_site", keys[keep].assign(block=site[keep], fold=site[keep])
        yield "without_DU_8164", keys[~keys[["subject_id", "image_subject_id"]].eq("TCGA-DU-8164").any(axis=1)]


def identity_test(blocks, repeats, seed=2026):
    """Permute MRI columns one-to-one within each block, using one draw for all six pairs."""
    rng = np.random.default_rng(seed)
    null = np.zeros((repeats, len(PAIRS)))
    observed = np.zeros(len(PAIRS))
    for loss in blocks:
        n = len(loss)
        # Reassign the diagonal and exclude exactly that donor from each row's comparison.
        difference = (loss.sum(axis=1, keepdims=True) - n * loss) / (n - 1)
        i = np.arange(n)
        observed += difference[i, i].sum(axis=0)
        perm = rng.random((repeats, n)).argsort(axis=1)
        null += difference[i, perm].sum(axis=1)
    target = PAIRS.index(TARGET)
    threshold = observed[target] - 1e-12
    return dict(estimate=float(observed[target] / sum(map(len, blocks))),
                p_one_sided=float((1 + (null[:, target] >= threshold).sum()) / (repeats + 1)),
                p_max_six=float((1 + (null.max(axis=1) >= threshold).sum()) / (repeats + 1)))


def summarize(losses, keys, repeats):
    # Drop both sides of singleton blocks. The original index order is fold, recipient, donor.
    keys = keys[keys.groupby("block").subject_id.transform("nunique") > 1]
    if keys.empty:
        return None, None
    selected = losses.iloc[keys.index].copy()
    selected.index = pd.MultiIndex.from_frame(keys[PATIENT_KEYS])
    diagonal = keys.subject_id.eq(keys.image_subject_id).to_numpy()
    own = selected[diagonal].sort_index()
    donors = selected[~diagonal].groupby(level=PATIENT_KEYS)
    donor = donors.mean().loc[own.index]
    matching = donor - own
    values = pd.concat({"own": own, "matching": matching, "vs_report": own.rsub(own.report, axis=0)}, axis=1)
    for method in CONTROLS:
        values["contrast", method] = own[method] - own[TARGET]
    stats = _paired_effects(values, repeats, 2026)
    methods = {m: dict(donor=float(donor[m].mean()), **{
        k: {key: stats[k, m][key] for key in ("estimate", "ci95")}
        for k in ("own", "matching", "vs_report")}) for m in own}
    blocks = []
    for _, group in keys.groupby("block"):
        n = group.subject_id.nunique()
        blocks.append(losses.iloc[group.index][PAIRS].to_numpy().reshape(n, n, -1))
    permutation = identity_test(blocks, repeats)
    np.testing.assert_allclose(permutation["estimate"], matching[TARGET].mean(), atol=1e-10)
    effects = {m + "_minus_target": stats["contrast", m] for m in CONTROLS}
    effects["matching"] = stats["matching", TARGET]
    detail = pd.DataFrame(dict(n_donors=donors.size(), own=own[TARGET], donor=donor[TARGET],
                               matching=matching[TARGET], **{m: own[m] for m in CONTROLS}))
    return dict(n=len(own), directed_swaps=int((~diagonal).sum()), methods=methods,
                effects=effects, permutation=permutation), detail.reset_index()


def grade_effects(detail, repeats):
    """Use grade only after scoring, without changing the MRI donor pools."""
    results = {}
    for grade, part in detail.groupby("grade"):
        d = part.set_index(PATIENT_KEYS)
        differences = pd.DataFrame(dict(matching=d.matching, vs_report=d.report - d.own,
                                        vs_lr=d.report_lr - d.own, vs_full=d[NAMES[15]] - d.own))
        results[str(grade)] = dict(n=len(d), own=float(d.own.mean()),
                                   **_paired_effects(differences, repeats, 2026))
    return results
