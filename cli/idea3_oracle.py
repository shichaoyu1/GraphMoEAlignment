"""Offline oracle analysis and fold-local frozen T2 probes. No backbone updates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from glioma.cli.idea3_anchor import atomic_csv
from glioma.cli.idea3_sequence_external import digest, source_files
from glioma.cli.utsw_authority import save_json, seed_all
from glioma.data.idea3_oracle import load_visible, descriptors, encode_t2
from glioma.data.utsw_authority import GradeEvidence
from glioma.eval.idea3_oracle import (bounds, evaluate, fit_predict, gains, probe_summary,
    shuffled_headroom, visible_features, REFERENCE, T2)
from glioma.eval.idea3_role_transition import _paired_effects
from glioma.eval.idea3_sequence_swap import PROBS
from glioma.models.idea3_sequence import SequenceGrade


def own_rows(path):
    d = pd.read_csv(path, dtype={"subject_id": str, "image_subject_id": str})
    return d[d.subject_id == d.image_subject_id].copy()


def index(frame):
    return pd.MultiIndex.from_frame(frame[["fold", "subject_id"]])


def outcomes(frame):
    return frame[PROBS].to_numpy(), frame.label.to_numpy()


def analyze_bounds(frame, repeats):
    q, y = outcomes(frame)
    tables, summary = [], {}
    for k, baseline in enumerate([T2, REFERENCE, 13], 1):
        data = bounds(q, y, k, baseline)
        data.index = index(frame)
        effects = data[["constant_gap", "personalization_gap", "first_read_gap"]].copy()
        effects["unrestricted_gap"] = data.baseline - data.oracle
        effects["t2_gap"] = data.baseline - data.t2_oracle
        summary[str(k)] = dict(
            baseline_mask=baseline, best_constant_mask=int(data.best_constant_mask.iloc[0]),
            risks=data[["baseline","best_constant","oracle","t2_oracle"]].mean().to_dict(),
            effects=_paired_effects(effects, repeats, 2026))
        tables.append(data.reset_index())
    summary["shuffled_two"] = shuffled_headroom(q, y, frame.fold.to_numpy(), repeats)
    return pd.concat(tables, ignore_index=True), summary


def features(frame, rows, images):
    report = np.array([rows[s]["features"][:-1] for s in frame.subject_id])
    return visible_features(report, frame.p_mask0.to_numpy(), frame.p_mask4.to_numpy(),
                            np.stack([images[s] for s in frame.subject_id]))


def score(frame, estimates):
    q, y = outcomes(frame)
    return evaluate(estimates, gains(q, y), (q[:, REFERENCE]-y)**2, index(frame))


def local_probes(frames, rows, scans):
    images = {sid: descriptors(x) for sid, x in scans.items()}
    train = frames["UTSW"]
    x = features(train, rows, images)
    target = gains(*outcomes(train))
    return {name: score(frame, fit_predict(x, target, features(frame, rows, images)))
            for name, frame in frames.items() if name != "UTSW"}


@torch.no_grad()
def verify_visible(model, frame, rows, scans, device):
    ids = frame.subject_id.tolist()
    molecular = torch.tensor([rows[s]["features"] for s in ids], device=device)
    x = torch.from_numpy(np.stack([scans[s] for s in ids])).float().to(device)
    evidence = GradeEvidence(x, molecular, torch.ones(len(x), 5, dtype=torch.bool, device=device),
                             torch.ones(len(x), dtype=torch.bool, device=device))
    t2 = encode_t2(model, scans, ids, device)
    encoded = torch.zeros(len(x), 4, t2.shape[1], device=device)
    encoded[:, 2] = torch.from_numpy(t2).to(device)
    masks = model.masks[[0, T2]][None].expand(len(x), -1, -1)
    pred = model.readout(evidence, encoded, masks)[:, :, 1].cpu().numpy()
    np.testing.assert_allclose(pred, frame[["p_mask0", "p_mask4"]], atol=1e-5, rtol=0)
    return dict(zip(ids, t2))


def fold_probes(args, folds, frames, dev, rows, scans):
    external = {name: own_rows(args.swap / name / "checkpoints.csv") for name in ("WAW", "TCGA")}
    predictions = {name: [] for name in external}
    held_out = []
    for k in folds:
        model = SequenceGrade()
        model.load_state_dict(torch.load(args.source / f"fold{k}_shared.pt", map_location="cpu", weights_only=True))
        model.to(args.device).eval()
        test = frames["UTSW"]
        test = test[test.fold == k]
        train = dev[k]
        if set(train.subject_id) & set(test.subject_id):
            raise ValueError("Overlapping development and evaluation subjects")
        targets = {"UTSW": test}
        for name, archived in external.items():
            selected = archived[archived.checkpoint == k].set_index("subject_id")
            targets[name] = selected.loc[frames[name].subject_id].reset_index()
        joined = pd.concat([train, *targets.values()], ignore_index=True)
        images = verify_visible(model, joined, rows, scans, args.device)
        x = features(train, rows, images)
        target = gains(*outcomes(train))
        for name, data in targets.items():
            pred = fit_predict(x, target, features(data, rows, images))
            if name == "UTSW":
                held_out.append(score(test, pred))
            else:
                predictions[name].append(pred)
        print(f"Fold {k} T2 replay passed, development={len(train)}, held out={len(test)}")
    result = {"UTSW": pd.concat(held_out, ignore_index=True)}
    for name, fits in predictions.items():
        mean = {key: np.mean([fit[key] for fit in fits], axis=0) for key in fits[0]}
        result[name] = score(frames[name], mean)
    return result


def run(args):
    seed_all()
    torch.backends.cudnn.allow_tf32 = False
    folds, records, source = source_files(args.source, args.smoke)
    archive = json.loads((args.swap / "summary.json").read_text(encoding="utf8"))
    if archive["mode"] != ("smoke" if args.smoke else "main") or archive["folds"] != folds:
        raise ValueError("Wrong exchange run")
    if digest(args.inputs) != archive["input_sha256"] or digest(args.metadata) != archive["metadata_sha256"]:
        raise ValueError("Input bundle or UTSW table differs from exchange run")
    for f, checksum in archive["source_sha256"].items():
        if (args.embeddings or f.endswith((".json", ".csv"))) and digest(args.source / f) != checksum:
            raise ValueError(f"UTSW source mismatch: {f}")
    frames = {name: own_rows(args.swap/name/"pair_predictions.csv").sort_values("subject_id")
              for name in ("UTSW", "WAW", "TCGA")}
    for name, d in frames.items():
        if d.subject_id.nunique() != len(d) or len(d) != archive["cohorts"][name]["all"]["raw"]["n"]:
            raise ValueError(f"Unexpected {name} roster")
    u = frames["UTSW"]
    aligned = source.set_index("subject_id").loc[u.subject_id]
    np.testing.assert_array_equal(aligned.fold, u.fold)
    np.testing.assert_allclose(aligned[PROBS], u[PROBS], atol=1e-5, rtol=0)
    dev = {}
    required = set(u.subject_id)
    if args.embeddings:
        for k in folds:
            table = pd.read_csv(args.source / f"fold{k}_dev.csv").rename(columns={"is_grade3":"label"})
            if not args.smoke and set(table.subject_id) != set(u.loc[u.fold == (k+1)%5, "subject_id"]):
                raise ValueError("Development split does not match the original fold")
            risk = ((table[PROBS].to_numpy() - table.label.to_numpy()[:, None])**2).mean(0)
            np.testing.assert_allclose(risk, records[k]["policy"]["dev_brier"], atol=1e-9, rtol=0)
            dev[k] = table
            required.update(table.subject_id)
    rows, scans = load_visible(args.metadata, args.data_root, args.source, args.inputs, sorted(required))
    for d in [*frames.values(), *dev.values()]:
        np.testing.assert_array_equal([rows[s]["label"] for s in d.subject_id], d.label)
    args.output.mkdir(parents=True, exist_ok=True)
    repeats = 100 if args.smoke else 10_000
    report = dict(mode=archive["mode"], bootstrap=repeats, swap_sha256=digest(args.swap/"summary.json"),
                  protocol="fold_embeddings" if args.embeddings else "pooled_utsw_descriptors", cohorts={})
    for name, frame in frames.items():
        patients, limits = analyze_bounds(frame, repeats)
        atomic_csv(patients, args.output / f"{name}_oracle.csv")
        report["cohorts"][name] = dict(n=len(frame), limits=limits)
        print(f"{name} n={len(frame)} oracle complete")
    results = (fold_probes(args, folds, frames, dev, rows, scans) if args.embeddings
               else local_probes(frames, rows, scans))
    for name, predictions in results.items():
        metrics = probe_summary(predictions, repeats)
        report["cohorts"][name]["probes"] = metrics
        atomic_csv(predictions, args.output / f"{name}_probes.csv")
        print(f"{name} image probe gain={metrics['image']['gain']['estimate']:+.6f}")
    save_json(args.output / "summary.json", report)
    print(f"Complete: {args.output / 'summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "swap", "data-root", "metadata", "inputs", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--embeddings", action="store_true")
    run(parser.parse_args())
