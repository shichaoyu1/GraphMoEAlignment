import numpy as np
import pandas as pd
import pytest

from glioma.cli.idea3_main import report_baseline, seed_effects
from glioma.eval.idea3_main import (TARGET, audit_pairs, grade_effects, identity_test, pair_losses,
                                    restrictions, summarize)
from glioma.eval.idea3_sequence_swap import PROBS


def grid():
    roster = {s: dict(label=i % 2, features=[i // 2, 1]) for i, s in enumerate("abc")}
    rows = []
    for i, row in roster.items():
        for j in roster:
            prediction = dict.fromkeys(PROBS, .5)
            prediction["p_mask12"] = .1 + .8 * roster[j]["label"]
            rows.append(dict(fold=0, subject_id=i, image_subject_id=j, label=row["label"],
                             reference_grade=2 + row["label"], p4=0., raw_p4=.1, **prediction))
    return roster, pd.DataFrame(rows).sample(frac=1, random_state=3)


def test_restriction_excludes_singletons_and_risks_average_losses():
    roster, frame = grid()
    losses = pair_losses(frame, dict.fromkeys(roster, .3))
    scopes = dict(restrictions(losses.index, roster))
    section, detail = summarize(losses, scopes["same_report"], 100)
    assert (section["n"], section["directed_swaps"]) == (2, 2)
    assert set(detail.subject_id) == {"a", "b"}
    assert section["methods"][TARGET]["matching"]["estimate"] == pytest.approx(.8)
    assert section["methods"]["uniform2"]["own"]["estimate"] == pytest.approx((.01 + 5*.25)/6)
    assert section["effects"]["report_minus_target"]["estimate"] == pytest.approx(.24)
    assert section["permutation"]["p_max_six"] >= section["permutation"]["p_one_sided"]
    _, all_rows = summarize(losses, scopes["all"], 100)
    grade = grade_effects(all_rows.assign(grade=all_rows.subject_id.map({"a":2, "b":3, "c":2})), 100)
    assert grade["2"]["matching"]["estimate"] == pytest.approx(.4)
    assert grade["3"]["matching"]["estimate"] == pytest.approx(.8)


def test_seed_mean_preserves_n_and_does_not_ensemble_probabilities():
    roster, frame = grid()
    baseline = dict.fromkeys(roster, .5)
    a = pair_losses(frame, baseline)
    b = pair_losses(frame.assign(p_mask12=1 - frame.p_mask12), baseline)
    mean = (a + b) / 2
    stats, table = summarize(mean, dict(restrictions(mean.index, roster))["all"], 100)
    assert stats["n"] == 3
    np.testing.assert_allclose(table.own, .41)
    assert seed_effects(mean)["matching"] == pytest.approx(0)
    assert seed_effects(mean)["vs_report"] == pytest.approx(-.16)


def test_permutation_reassigns_entire_columns_and_counts_ties():
    a = np.repeat(np.array([[.1, .9], [.9, .1]])[:, :, None], 6, axis=2)
    result = identity_test([a], 5000)
    assert result["estimate"] == pytest.approx(.8)
    assert result["p_one_sided"] == pytest.approx(.5, abs=.03)
    assert result["p_max_six"] == result["p_one_sided"]
    assert identity_test([a * 0], 100)["p_one_sided"] == 1.


def test_pair_audit_checks_fold_grid_labels_and_protected_outputs():
    roster, frame = grid()
    folds = dict.fromkeys(roster, 0)
    assert not any(audit_pairs(frame, roster, folds).values())
    for key, value in (("image_subject_id", "other"), ("label", 2), ("raw_p4", .12),
                       ("p4", .1), ("p_mask0", .9), ("p_mask12", np.nan)):
        invalid = frame.copy()
        invalid.loc[0, key] = value
        with pytest.raises(ValueError):
            audit_pairs(invalid, roster, folds)


def test_independent_report_model_excludes_test_dev_and_external_labels():
    patients = {i: dict(label=i % 2, features=[i % 2, 1]) for i in range(10)}
    folds = {i: i // 2 for i in patients}
    ext = {"X": dict(label=0, features=[1, 1])}
    original = report_baseline({"UTSW": patients, "WAW": ext}, folds, False)
    ext["X"]["label"] = 1
    assert original == report_baseline({"UTSW": patients, "WAW": ext}, folds, False)
    for i in range(4):
        patients[i]["label"] ^= 1
    changed = report_baseline({"UTSW": patients, "WAW": ext}, folds, False)
    for i in (0, 1):
        assert original["UTSW"][i] == changed["UTSW"][i]
