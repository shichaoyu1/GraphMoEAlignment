import numpy as np
import pandas as pd

from glioma.eval.idea3_oracle import (bounds, evaluate, fit_predict, gains,
                                      visible_features, PAIRS)


def test_oracle_bound_decomposition_and_first_read():
    q = np.full((2, 16), .5)
    q[:, 3] = [0., 1.]
    q[:, 5] = [.1, .1]
    q[:, 6] = [.8, .8]
    q[:, 12] = [.6, .4]
    frame = bounds(q, np.array([0, 1]), 2, 12)
    assert frame.oracle_mask.tolist() == [3, 3]
    assert frame.t2_oracle_mask.tolist() == [5, 6]
    assert (frame.best_constant_mask == 6).all()
    np.testing.assert_allclose(frame.baseline - frame.oracle,
                               frame.constant_gap + frame.personalization_gap + frame.first_read_gap)


def test_holdout_grades_and_future_scans_cannot_affect_policy():
    rng = np.random.default_rng(3)
    x = visible_features(rng.random((8,3)), rng.random(8), rng.random(8), rng.random((8,4)))
    y = np.arange(8) % 2
    q = rng.random((8, 16))
    pred = fit_predict(x, gains(q, y), x)
    index = pd.MultiIndex.from_arrays([y, np.arange(8)], names=["fold", "subject_id"])
    old = evaluate(pred, gains(q, y), (q[:,12]-y)**2, index)
    q[:,PAIRS] = rng.random((8, 3))
    new = evaluate(pred, gains(q, 1-y), (q[:,12]-(1-y))**2, index)
    pd.testing.assert_series_equal(old["mask"], new["mask"])
    np.testing.assert_allclose(old.loc[old.method=="constant", "allocation_gain"], 0.)


def test_reassignment_never_pools_different_folds():
    idx = pd.MultiIndex.from_arrays([[0,0,1,1], list("abcd")], names=["fold","subject_id"])
    target = np.array([[1,0,0], [0,1,0], [1,0,0], [1,0,0]], dtype=float)
    frame = evaluate({"image":target},target,np.ones(4),idx)
    np.testing.assert_allclose(frame.allocation_gain, [.5,.5,0.,0.])
