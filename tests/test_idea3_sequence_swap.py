import numpy as np
import pandas as pd
import pytest

from glioma.eval.idea3_sequence import BY_COST
from glioma.eval.idea3_sequence_swap import PROBS, average_fits, score, summarize


def predictions(ids, checkpoints):
    result = []
    for fit in checkpoints:
        for recipient in ids:
            for donor in ids:
                values = np.arange(16) / 100 + .05 * fit + .1 * ids.index(donor)
                result.append(dict(checkpoint=fit, subject_id=recipient, image_subject_id=donor,
                                   p4=0., raw_p4=.15, **dict(zip(PROBS, values))))
    frame = pd.DataFrame(result)
    frame["p_mask0"] = .4
    return frame


def test_pairing_and_uniform_cost_average_loss_after_ensemble():
    ids = ["a", "b", "c"]
    rows = [dict(subject_id=sid, label=j % 2) for j, sid in enumerate(ids)]
    frame = predictions(ids, range(5))
    wide = average_fits(frame, rows, range(5), "external")
    _, patients = score(wide)
    stats = summarize(patients, 50)
    assert stats["directed_swaps"] == 6
    assert len(stats["subsets"]) == 16
    assert stats["subsets"]["report"]["matching"]["estimate"] == pytest.approx(0)
    p = np.asarray(BY_COST[2])[None, :] / 100 + np.array([.1, .2, .3])[:, None]
    y = np.array([0, 1, 0])[:, None]
    own = ((p - y) ** 2).mean()
    donor = np.mean([((np.roll(p, k, axis=0) - y) ** 2).mean() for k in (1, 2)])
    assert stats["budgets"]["2"]["own"]["estimate"] == pytest.approx(own)
    assert stats["budgets"]["2"]["matching"]["estimate"] == pytest.approx(donor - own)


def test_fold_grid_rejects_duplicate_or_cross_fold_donor():
    rows = [dict(subject_id=sid, label=i) for i, sid in enumerate(["a", "b"])]
    frame = predictions(["a", "b"], [3])
    for sid in ("b", "other-fold"):
        frame.loc[0, "image_subject_id"] = sid
        with pytest.raises(ValueError, match="grid"):
            average_fits(frame, rows, [3], 3)
