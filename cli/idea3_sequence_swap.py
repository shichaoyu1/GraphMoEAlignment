"""Frozen, exhaustive MRI exchange for UTSW, WAW and TCGA."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from glioma.cli.idea3_anchor import atomic_csv
from glioma.cli.idea3_sequence_external import digest, infer_subsets, source_files
from glioma.cli.utsw_authority import save_json, seed_all
from glioma.data.idea3 import fixed_view, image_sources
from glioma.data.idea3_sequence_external import load_bundle
from glioma.data.utsw_authority import cohort, fixed_folds
from glioma.eval.idea3_sequence import NAMES
from glioma.eval.idea3_sequence_external import FIXED
from glioma.eval.idea3_sequence_swap import PROBS, analyze, average_fits, offsets_from_utsw
from glioma.models.idea3_sequence import SequenceGrade
from glioma.visualization.idea3_sequence_swap import write_results


def utsw_images(rows, source, data_root):
    scans = []
    for row in rows:
        sid = row["subject_id"]
        cached = source / "cache" / f"{sid}.npz"
        if cached.is_file() and cached.stat().st_size:
            with np.load(cached) as saved:
                scans.append(saved["images"])
        else:
            _, volumes, _ = image_sources(data_root / sid)
            scans.append(fixed_view(volumes))
    return torch.from_numpy(np.stack(scans))


def infer_fold(model, rows, scans, fold, args):
    _, recipient, donor, q, p4, raw = infer_subsets(model, rows, scans, args.device, args.batch_size)
    if (p4 != 0).any():
        raise ValueError("Forbidden grade received probability after projection")
    ids = np.asarray([r["subject_id"] for r in rows])
    return pd.DataFrame(q, columns=PROBS).assign(checkpoint=fold, subject_id=ids[recipient],
        image_subject_id=ids[donor], raw_p4=raw[:, 0], p4=p4[:, 0])


def replay(actual, expected, context):
    aligned = actual.reindex(expected.index)
    error = (aligned - expected).abs()
    if len(actual) != len(expected) or not np.isfinite(error.to_numpy()).all():
        raise ValueError(f"{context} replay has different patients or missing predictions")
    worst = float(error.to_numpy().max())
    if worst > 1e-5:
        raise ValueError(f"{context} replay error {worst:.8g} at {error.stack().idxmax()}")
    print(f"{context} replay max error={worst:.3g}")
    return worst


def replay_external(wide, path, name):
    archive = pd.read_csv(path, dtype={"subject_id": str, "image_subject_id": str})
    archived = archive[(archive["mode"] == "raw") & archive.model.isin(FIXED)]
    keys = ["subject_id", "image_subject_id"]
    expected = archived.pivot(index=keys, columns="model", values="p3")[list(FIXED)]
    expected.columns = [PROBS[i] for i in FIXED.values()]
    return replay(wide.set_index(keys)[expected.columns], expected, name)


def run(args):
    seed_all()
    torch.backends.cudnn.allow_tf32 = False
    folds, _, oof = source_files(args.source, args.smoke)
    metadata = cohort(args.metadata)
    assignment = fixed_folds(metadata)
    active = {r["subject_id"]: r for r in metadata if r["active"] and r["label"] is not None}
    if not args.smoke and set(active) != set(oof.subject_id):
        raise ValueError("Unexpected UTSW active cohort")
    for r in oof.itertuples():
        if assignment[r.subject_id] != r.fold or active[r.subject_id]["label"] != r.is_grade3:
            raise ValueError(f"UTSW fold or grade mismatch for {r.subject_id}")
    external = load_bundle(args.inputs)
    offsets = offsets_from_utsw(oof) if oof.is_grade3.nunique() == 2 else None
    files = ["summary.json", "oof_predictions.csv"] + [f"fold{k}_shared.pt" for k in folds]
    hashes = {f: digest(args.source / f) for f in files}
    input_hash = digest(args.inputs)
    if args.reference and not args.smoke:
        previous = json.loads((args.reference / "summary.json").read_text(encoding="utf8"))
        if previous["input_sha256"] != input_hash or previous["source_sha256"] != hashes:
            raise ValueError("External reference used different inputs or UTSW checkpoints")
    reps = 100 if args.smoke else 10_000
    result = dict(mode="smoke" if args.smoke else "main", bootstrap=reps, folds=folds, masks=NAMES,
                  source_sha256=hashes, metadata_sha256=digest(args.metadata), input_sha256=input_hash,
                  external_logit_offsets=offsets, replay={}, cohorts={})
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoints = {name: [] for name in ["UTSW", *external]}
    blocks = []
    for k in folds:
        model = SequenceGrade()
        model.load_state_dict(torch.load(args.source / f"fold{k}_shared.pt", map_location="cpu", weights_only=True))
        model.to(args.device).eval()
        part = oof[oof.fold == k].set_index("subject_id")
        rows = [active[sid] for sid in part.index]
        scans = utsw_images(rows, args.source, args.data_root)
        predictions = infer_fold(model, rows, scans, k, args)
        own = predictions[predictions.subject_id == predictions.image_subject_id].set_index("subject_id")
        result["replay"][f"UTSW_fold{k}"] = replay(own[PROBS], part[PROBS], f"UTSW fold {k}")
        checkpoints["UTSW"].append(predictions)
        blocks.append(average_fits(predictions, rows, [k], k))
        for name, (patients, images) in external.items():
            checkpoints[name].append(infer_fold(model, patients, images, k, args))
        print(f"Finished checkpoint {k} for all cohorts")
    for name, parts in checkpoints.items():
        folder = args.output / name
        folder.mkdir(exist_ok=True)
        fits = pd.concat(parts, ignore_index=True)
        if name == "UTSW":
            rows = list(active.values())
            wide = pd.concat(blocks, ignore_index=True)
        else:
            rows, _ = external[name]
            wide = average_fits(fits, rows, folds, "external")
            if args.reference:
                result["replay"][name] = replay_external(wide, args.reference / name / "pair_predictions.csv", name)
        stats, patients = analyze(wide, rows, None if name == "UTSW" else offsets, reps)
        result["cohorts"][name] = stats
        atomic_csv(fits, folder / "checkpoints.csv")
        atomic_csv(wide, folder / "pair_predictions.csv")
        atomic_csv(patients, folder / "patient_results.csv")
        print(f"{name} n={stats['all']['raw']['n']} swaps={stats['all']['raw']['directed_swaps']}")
    write_results(result, args.output)
    save_json(args.output / "summary.json", result)
    print(f"Complete: {args.output / 'summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "metadata", "data-root", "inputs", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
