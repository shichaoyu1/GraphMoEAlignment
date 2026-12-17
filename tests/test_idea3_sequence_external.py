import numpy as np
import pandas as pd
import pytest
import torch

from glioma.cli.idea3_sequence_external import infer
from glioma.data.utsw_authority import features, molecular_record
from glioma.eval.idea3_sequence import fit_policy
from glioma.eval.idea3_sequence_external import METHODS, FIXED, analyze, calibration, ensemble, shifted
from glioma.models.idea3_sequence import SequenceGrade


def test_utsw_intercepts_use_adaptive_decisions():
    q = np.tile(np.linspace(.15, .85, 16), (4, 1))
    oof = pd.DataFrame(q, columns=[f"p_mask{i}" for i in range(16)])
    oof["adaptive_mask"] = [3, 5, 9, 3]
    oof["is_grade3"] = [0, 1, 0, 0]
    offsets = calibration(oof)
    for name, mask in {**FIXED, "adaptive": oof.adaptive_mask.to_numpy()}.items():
        assert shifted(q[np.arange(4), mask], offsets[name]).mean() == pytest.approx(.25)


def test_five_fit_probabilities_cost_and_tcga_restrictions():
    ids = ["a", "b", "TCGA-DU-8164", "c", "d", "solo"]
    rows = [dict(subject_id=sid, label=i % 2, tss=tss)
            for i, (sid, tss) in enumerate(zip(ids, ["CS", "CS", "DU", "DU", "DU", "HT"]))]
    folds = list(range(5))
    frame = pd.DataFrame([
        dict(subject_id=a, image_subject_id=b, checkpoint=k, model=name,
             mask=FIXED.get(name, 5 if k == 0 else 12), p4=0., raw_p4=.2,
             p3=.3 if name == "report" else (.1 + .1*k if a == b else .8))
        for a in ids for b in ids for k in folds for name in METHODS])
    data = ensemble(frame, rows, folds)
    assert set(data[data.model == "adaptive"].sequence_count) == {3}
    assert set(data[data.model == "t2_flair"].sequence_count) == {2}
    stats, _, results = analyze(data, rows, dict.fromkeys(METHODS, 0.), 100)
    assert stats["all"]["raw"]["directed_swaps"] == 30
    assert stats["within_site"]["raw"]["directed_swaps"] == 8
    assert stats["without_DU_8164"]["raw"]["directed_swaps"] == 20
    assert stats["all"]["raw"]["models"]["report"]["matching"]["estimate"] == pytest.approx(0)
    assert stats["all"]["raw"]["models"]["full"]["own"]["estimate"] == pytest.approx((.3**2+.7**2)/2)
    drop = results[results.scope == "without_DU_8164"]
    assert "TCGA-DU-8164" not in set(drop.subject_id) and (drop.n_donors == 4).all()
    with pytest.raises(ValueError, match="exactly one"):
        ensemble(frame.iloc[:-1], rows, folds)


def test_frozen_paths_ignore_target_grade_and_unselected_sequences():
    torch.manual_seed(101)
    model = SequenceGrade().eval()
    rows = []
    for i, mgmt in enumerate(["methylated", "unmethylated"]):
        rec = molecular_record({"IDH": "mutated", "1p19Q CODEL": "co-deleted",
                                "IDH_Testing Method": "NGS", "Tumor Type": "OLIGODENDROGLIOMA, NOS",
                                "MGMT": mgmt})
        rows.append(dict(subject_id=str(i), features=features(rec), label=i))
    scans = torch.randn(2, 4, 64, 64, 64)
    policy = fit_policy(np.random.default_rng(3).random((12, 16)), np.arange(12) % 2)
    original, _ = infer(model, policy, rows, scans, 0, "cpu", 2)
    changed, _ = infer(model, policy, [dict(r, label=1-r["label"]) for r in rows], scans, 0, "cpu", 2)
    pd.testing.assert_frame_equal(original, changed)
    scans[:, :2] = 100
    perturbed, _ = infer(model, policy, rows, scans, 0, "cpu", 2)
    keep = original.model.isin(["report", "t2", "t2_flair"])
    np.testing.assert_allclose(original[keep].p3, perturbed[keep].p3, atol=1e-6)
    assert original.groupby("subject_id").raw_p4.nunique().max() == 1
    assert (original.p4 == 0).all()
