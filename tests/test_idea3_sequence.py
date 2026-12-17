from dataclasses import replace

import numpy as np
import pytest
import torch

from glioma.cli.idea3_sequence import partitions, route
from glioma.data.utsw_authority import GradeEvidence
from glioma.eval.idea3_sequence import BY_COST, choose_second, fit_policy, score, summarize
from glioma.models.idea3_sequence import SequenceGrade


def test_outer_partition_keeps_labels_out_of_selection():
    rows = [dict(subject_id=str(i), active=i < 5) for i in range(10)]
    folds = {str(i): i % 5 for i in range(10)}
    for k in range(5):
        train, dev, test = partitions(rows, folds, k, False)
        assert test == [rows[k]] and dev == [rows[(k + 1) % 5]]
        assert len(train) == 6
        assert all(folds[r["subject_id"]] not in (k, (k + 1) % 5) for r in train)


@torch.no_grad()
def test_unseen_mri_cannot_change_route_or_grade():
    torch.manual_seed(1)
    model = SequenceGrade().eval()
    assert model.masks.sum(1).bincount().tolist() == [1, 4, 6, 4, 1]
    molecular = torch.zeros(2, 13)
    molecular[:, [1, 4, 9, 12]] = 1
    inputs = GradeEvidence(torch.randn(2, 4, 64, 64, 64), molecular,
                           torch.ones(2, 5, dtype=torch.bool), torch.ones(2, dtype=torch.bool))
    q = model(inputs)
    assert (q[..., 2] == 0).all()
    torch.testing.assert_close(q.sum(-1), torch.ones(2, 16))
    torch.testing.assert_close(q[:, -1:], model(inputs, True))
    policy = fit_policy(np.random.default_rng(7).random((12, 16)), np.arange(12) % 2)
    second, original = route(model, inputs, policy)
    masks = (1 << policy["first"]) | (1 << second)
    visible = model.masks[masks]
    hidden = inputs.images.masked_fill(~visible[:, :, None, None, None], float("nan"))
    changed = replace(inputs, images=hidden)
    new_second, observed = route(model, changed, policy)
    np.testing.assert_array_equal(new_second, second)
    np.testing.assert_array_equal(observed, original)
    torch.testing.assert_close(model(changed)[range(2), masks], q[range(2), masks])
    # The choice cannot see even the eventual second sequence.
    hidden[:, torch.arange(4) != policy["first"]] = 100.
    new_second, observed = route(model, changed, policy)
    np.testing.assert_array_equal(new_second, second)
    np.testing.assert_array_equal(observed[:, :2], original[:, :2])


def test_sequential_ridge_and_report_control():
    q = np.full((12, 16), .8)
    q[:, 1] = np.repeat([.2, .6], 6)
    q[:, 3] = np.repeat([.1, .7], 6)
    q[:, 5] = np.repeat([.7, .1], 6)
    policy = fit_policy(q, np.zeros(12))
    assert policy["first"] == 0
    np.testing.assert_array_equal(choose_second(policy, q[:, 0], q[:, 1]), np.repeat([1, 2], 6))
    assert len(set(choose_second(policy, q[:, 0]))) == 1


def test_expected_loss_and_paired_summary():
    dev = np.full((6, 16), .9)
    dev[:, [0, 15]] = 0
    policy = fit_policy(dev, np.zeros(6))
    assert policy["mix"] == dict(low=0, high=15, weight_low=.5)
    q = np.zeros((2, 16))
    q[:, 15] = 1
    q[:, BY_COST[2][:3]] = 1
    y = np.array([0, 1])
    seconds = choose_second(policy, q[:, 0], q[:, 1 << policy["first"]])
    pair = (1 << policy["first"]) | (1 << seconds)
    seq = np.column_stack([q[:, 0], q[:, 1 << policy["first"]], q[np.arange(2), pair]])
    args = (0, ["a", "b"], y, q, q[:, 15], policy, seconds)
    frame = score(*args, seq)
    assert (frame.mixture == .5).all() and (frame.random2 == .5).all()
    assert summarize(frame, True)["adaptive_supported"] is None
    with pytest.raises(ValueError, match="disagree"):
        score(*args, seq + .01)
