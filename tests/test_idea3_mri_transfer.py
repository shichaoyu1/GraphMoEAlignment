import numpy as np
import pandas as pd

from glioma.eval.idea3_mri_transfer import CAPS, bounded_probability, transfer_predictions, worst_excess
from glioma.objectives.idea3_mri_mix import READ_ONLY


def test_pointwise_bounds_hold_for_both_labels_including_probability_endpoints():
    m, f = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101))
    for cap in CAPS:
        bounded = bounded_probability(m, f, cap)
        constant = m + 2 * cap / (1 + cap) * (f - m)
        for q in (bounded, constant):
            assert worst_excess(m, q).max() <= cap + 1e-12
        assert (abs(f - bounded) <= abs(f - constant) + 1e-12).all()
    np.testing.assert_array_equal(bounded_probability(m, f, 0), m)
    np.testing.assert_array_equal(bounded_probability(m, f, 1), f)


def test_weights_applied_per_checkpoint_before_ensembling():
    rows, fits, folds = [], [], {}
    for k in range(5):
        rows.append(dict(fold=k, subject_id="a", image_subject_id="a", condition="own", label=0,
                         molecular_projected=.2, read_only_residual=.2 + k / 10, learned_joint=.5, acf=.5))
        fits.append(dict(fold=k, method="adaptive", budget="0", source=READ_ONLY, a=0., b=k/4))
        folds[str(k)] = dict(train_grade3_prior=.4)
    study = dict(folds=folds, fitted_parameters=fits)
    frame = pd.DataFrame(rows)
    result = transfer_predictions(frame, study)
    changed = transfer_predictions(frame.assign(label=1), study)
    value = result[result.method.eq("adaptive")].p3.item()
    expected = np.mean([.2 + k / 4 * (k / 10)**2 for k in range(5)])
    assert abs(value - expected) < 1e-12
    np.testing.assert_array_equal(result.p3, changed.p3)
