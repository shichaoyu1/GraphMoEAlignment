"""Hindsight bounds, deployable gain predictors and paired frozen-policy diagnostics."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from glioma.eval.idea3_role_transition import _paired_effects
from glioma.eval.idea3_sequence import BY_COST, NAMES

T2 = 4
PAIRS = (5, 6, 12)
REFERENCE = 12


def bounds(q, y, budget, baseline):
    """Truth is used only for retrospective limits, never for policy selection."""
    masks = np.asarray(BY_COST[budget])
    feasible = masks[(masks & T2) != 0]
    loss = (q - y[:, None]) ** 2
    any_mask = masks[loss[:, masks].argmin(1)]
    after_t2 = feasible[loss[:, feasible].argmin(1)]
    best_constant = int(feasible[loss[:, feasible].mean(0).argmin()])
    idx = np.arange(len(y))
    return pd.DataFrame(dict(
        budget=budget, baseline_mask=baseline, baseline=loss[idx, baseline],
        best_constant_mask=best_constant, best_constant=loss[:, best_constant],
        oracle_mask=any_mask, oracle=loss[idx, any_mask],
        t2_oracle_mask=after_t2, t2_oracle=loss[idx, after_t2],
        constant_gap=loss[idx, baseline]-loss[:, best_constant],
        personalization_gap=loss[:, best_constant]-loss[idx, after_t2],
        first_read_gap=loss[idx, after_t2]-loss[idx, any_mask]))


def shuffled_headroom(q, y, folds, repeats=10000):
    """How much apparent headroom remains just from choosing with knowledge of grade?"""
    rng = np.random.default_rng(2026)
    shuffled = np.empty((repeats, len(y)), dtype=int)
    for fold in np.unique(folds):
        ix = np.flatnonzero(folds == fold)
        shuffled[:, ix] = y[ix][rng.random((repeats, len(ix))).argsort(1)]
    losses = (q[:, PAIRS][None, :, :] - shuffled[:, :, None]) ** 2
    gap = losses.mean(1).min(1) - losses.min(2).mean(1)
    return dict(mean=float(gap.mean()), range95=np.quantile(gap, [.025, .975]).tolist())


def visible_features(report, p_report, p_first, image):
    """No other mask scores or grade fields cross this interface."""
    p = np.clip(p_first, 1e-7, 1 - 1e-7)
    entropy = -p*np.log(p) - (1-p)*np.log1p(-p)
    base = np.column_stack([report, p_report])
    score = np.column_stack([base, p_first])
    uncertainty = np.column_stack([score, entropy, np.abs(p_first-p_report)])
    return dict(report=base, score=score, uncertainty=uncertainty,
                image=np.column_stack([uncertainty, image]))


def gains(q, y):
    loss = (q[:, PAIRS] - y[:, None]) ** 2
    return loss[:, -1:] - loss


def fit_predict(train, target, test):
    """Predict the two loss differences relative to T2+FLAIR with fixed shrinkage."""
    estimates = {"constant": np.broadcast_to(target.mean(0), (len(test["report"]), len(PAIRS)))}
    for key, x in train.items():
        center, sd = x.mean(0), x.std(0)
        keep = sd > 1e-6
        if not keep.any():
            estimates[key] = estimates["constant"]
            continue
        scale = sd[keep].clip(min=.01)
        z = (x[:, keep]-center[keep])/scale
        new = (test[key][:, keep]-center[keep])/scale
        estimates[key] = Ridge(alpha=len(x)).fit(z, target).predict(new)
    return estimates


def evaluate(pred, target, reference_loss, index):
    result = []
    for method, scores in pred.items():
        choice = scores.argmax(1)
        gain = target[np.arange(len(choice)), choice]
        # Fix how often each action is used and average over all within-fold assignments.
        expected = np.zeros(len(choice))
        folds = index.get_level_values("fold")
        for fold in folds.unique():
            group = folds == fold
            frequencies = np.bincount(choice[group], minlength=len(PAIRS)) / group.sum()
            expected[group] = target[group] @ frequencies
        frame = pd.DataFrame(dict(method=method, mask=np.asarray(PAIRS)[choice],
                                  own=reference_loss-gain, gain=gain,
                                  allocation_gain=gain-expected,
                                  gain_mse=((scores[:, :2]-target[:, :2])**2).mean(1),
                                  correct=np.isclose(gain, target.max(1)).astype(float)), index=index)
        for j in range(2):
            frame["pred_"+NAMES[PAIRS[j]]] = scores[:, j]
            frame["true_"+NAMES[PAIRS[j]]] = target[:, j]
        result.append(frame.reset_index())
    return pd.concat(result, ignore_index=True)


def probe_summary(frame, repeats):
    tables = {k: frame.pivot(index=["fold","subject_id"], columns="method", values=k)
              for k in ("own", "gain", "gain_mse", "correct", "allocation_gain")}
    scores = {}
    for method in tables["gain"]:
        scores[method, "gain"] = tables["gain"][method]
        scores[method, "vs_constant"] = tables["own"].constant - tables["own"][method]
        scores[method, "vs_report"] = tables["own"].report - tables["own"][method]
        scores[method, "vs_uncertainty"] = tables["own"].uncertainty - tables["own"][method]
        scores[method, "allocation_gain"] = tables["allocation_gain"][method]
        scores[method, "mse_improvement"] = tables["gain_mse"].constant - tables["gain_mse"][method]
    effects = _paired_effects(pd.DataFrame(scores), repeats, 2026)
    return {m: dict(own=float(tables["own"][m].mean()), accuracy=float(tables["correct"][m].mean()),
                    gain_mse=float(tables["gain_mse"][m].mean()),
                    masks={str(k): int(v) for k,v in frame[frame.method == m]["mask"].value_counts().items()},
                    **{key: value for (name,key), value in effects.items() if m == name})
            for m in tables["gain"]}
