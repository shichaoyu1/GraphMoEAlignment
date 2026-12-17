"""Development-only selection and patient-paired evaluation at a two-sequence budget."""

import numpy as np
import pandas as pd

from glioma.data.utsw_dataset import MODALITIES
from glioma.eval.idea3_role_transition import paired_effect

BY_COST = tuple(tuple(i for i in range(16) if bin(i).count("1") == k) for k in range(5))
NAMES = ["+".join(m for i, m in enumerate(MODALITIES) if mask & (1 << i)) or "report"
         for mask in range(16)]
PRIMARY = "fixed2_minus_adaptive"


def fit_policy(q, y):
    """q contains projected P(G3) for all 16 masks on active development cases."""
    losses = (q - y[:, None]) ** 2
    risk = losses.mean(0)
    fixed = [min(group, key=risk.__getitem__) for group in BY_COST]
    # Anchor the first read to the better single of the selected pair.
    first = min((i for i in range(4) if fixed[2] & (1 << i)), key=lambda i: risk[1 << i])
    seconds = [i for i in range(4) if i != first]
    pairs = [(1 << first) | (1 << i) for i in seconds]
    x = q[:, [0, 1 << first]]
    center, scale = x.mean(0), x.std(0).clip(min=.01)
    z = (x - center) / scale
    # Ridge on per-patient candidate losses, with an unpenalized intercept.
    target = losses[:, pairs]
    coefficients = np.linalg.solve(z.T @ z + len(z) * np.eye(2), z.T @ (target - target.mean(0)))
    report_slope = z[:, 0] @ (target - target.mean(0)) / (z[:, 0] @ z[:, 0] + len(z))

    # Extreme points of the simplex intersected with E[cost]=2, including pure k=2.
    mixtures = [(fixed[2], fixed[2], 1.)]
    mixtures.extend((fixed[lo], fixed[hi], (hi - 2) / (hi - lo))
                    for lo in (0, 1) for hi in (3, 4))
    low, high, weight = min(mixtures, key=lambda t: t[2] * risk[t[0]] + (1 - t[2]) * risk[t[1]])
    return dict(fixed=fixed, first=first, seconds=seconds, center=center.tolist(), scale=scale.tolist(),
                coefficients=coefficients.tolist(), report_slope=report_slope.tolist(),
                intercept=target.mean(0).tolist(),
                mix=dict(low=low, high=high, weight_low=weight), dev_brier=risk.tolist())


def choose_second(policy, report, first=None):
    if first is None:
        z = (report[:, None] - policy["center"][0]) / policy["scale"][0]
        adjustment = z * policy["report_slope"]
    else:
        x = np.column_stack([report, first])
        z = (x - policy["center"]) / policy["scale"]
        adjustment = z @ policy["coefficients"]
    predicted_loss = adjustment + policy["intercept"]
    return np.asarray(policy["seconds"])[predicted_loss.argmin(1)]


def score(fold, ids, y, q, dedicated, policy, seconds, sequential):
    loss = (q - y[:, None]) ** 2
    masks = (1 << policy["first"]) | (1 << seconds)
    report_masks = (1 << policy["first"]) | (1 << choose_second(policy, sequential[:, 0]))
    replay = np.column_stack([q[:, 0], q[:, 1 << policy["first"]], q[np.arange(len(y)), masks]])
    error = np.abs(sequential - replay).max(1)
    if not np.all(error <= 1e-5):
        raise ValueError(f"Sequential and enumerated predictions disagree: {error.max():.8g}")
    mix = policy["mix"]
    w = mix["weight_low"]
    data = dict(fold=fold, subject_id=ids, is_grade3=y, first=MODALITIES[policy["first"]],
                second=[MODALITIES[i] for i in seconds], adaptive_mask=masks, replay_error=error,
                p_report=sequential[:, 0], p_first=sequential[:, 1], p_adaptive=sequential[:, 2],
                report_route_mask=report_masks, report_route=loss[np.arange(len(y)), report_masks],
                p_dedicated=dedicated, adaptive=(replay[:, 2] - y) ** 2, dedicated=(dedicated - y) ** 2,
                random2=loss[:, BY_COST[2]].mean(1),
                mixture=w * loss[:, mix["low"]] + (1 - w) * loss[:, mix["high"]])
    for k, mask in enumerate(policy["fixed"]):
        data[f"fixed{k}"] = loss[:, mask]
        data[f"mask{k}"] = mask
    for i in range(16):
        data[f"p_mask{i}"] = q[:, i]
    return pd.DataFrame(data)


def summarize(frame, smoke):
    df = frame.set_index(["fold", "subject_id"])
    repetitions = 100 if smoke else 10_000

    def effect(values):
        return paired_effect(values, repetitions=repetitions)

    costs = {f"fixed{k}": k for k in range(5)}
    costs.update(dedicated=4, random2=2, mixture=2, report_route=2, adaptive=2)
    contrasts = [("fixed2", "adaptive"), ("report_route", "adaptive"),
                 ("random2", "adaptive"), ("mixture", "adaptive"),
                 ("fixed2", "fixed4"), ("fixed2", "dedicated"), ("fixed0", "fixed2"),
                 ("fixed0", "fixed4"), ("adaptive", "fixed4"), ("adaptive", "dedicated")]
    differences = {f"{a}_minus_{b}": effect(df[a] - df[b]) for a, b in contrasts}
    return dict(mode="smoke" if smoke else "main", n=len(df), bootstrap=repetitions,
                primary=PRIMARY, adaptive_supported=None if smoke else differences[PRIMARY]["ci95"][0] > 0,
                sequence_order=list(MODALITIES), masks=NAMES, max_replay_error=float(df.replay_error.max()),
                changed_vs_fixed=int((df.adaptive_mask != df.mask2).sum()),
                changed_vs_report=int((df.adaptive_mask != df.report_route_mask).sum()),
                methods={name: dict(cost=cost, **effect(df[name])) for name, cost in costs.items()},
                differences=differences,
                all_subsets={name: effect((df[f"p_mask{i}"] - df.is_grade3) ** 2)
                             for i, name in enumerate(NAMES)},
                routes=frame.groupby(["fold", "first", "second"]).size().reset_index(name="n").to_dict("records"))
