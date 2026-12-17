"""Evaluate frozen UTSW sequence policies on WAW and TCGA, without target fitting."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from glioma.cli.idea3_anchor import atomic_csv
from glioma.cli.idea3_sequence import grade3, route
from glioma.cli.utsw_authority import save_json, seed_all
from glioma.data.idea3_sequence_external import load_bundle
from glioma.data.utsw_authority import GradeEvidence, compile_grade
from glioma.eval.idea3_rule_mri_swap import EXPECTED_FOLD_SIZES
from glioma.eval.idea3_sequence import choose_second
from glioma.eval.idea3_sequence_external import analyze, calibration, ensemble, FIXED
from glioma.models.idea3_sequence import SequenceGrade


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_files(source, smoke):
    summary = json.loads((source / "summary.json").read_text(encoding="utf8"))
    oof = pd.read_csv(source / "oof_predictions.csv")
    folds = list(range(1 if smoke else 5))
    if not smoke and (summary["mode"] != "main" or len(summary["folds"]) != 5 or
                      tuple(oof.groupby("fold").size()) != EXPECTED_FOLD_SIZES or
                      oof.subject_id.nunique() != sum(EXPECTED_FOLD_SIZES)):
        raise ValueError("Use the completed UTSW sequence run with all five shared checkpoints")
    if set(oof.is_grade3) != {0, 1} and not smoke:
        raise ValueError("Expected UTSW grade 2 and grade 3 patients")
    for k in folds:
        part = oof[oof.fold == k]
        policy = summary["folds"][k]["policy"]
        second = choose_second(policy, part.p_report.to_numpy(), part.p_first.to_numpy())
        if not np.array_equal((1 << policy["first"]) | (1 << second), part.adaptive_mask):
            raise ValueError(f"UTSW adaptive decisions do not replay at fold {k}")
    return folds, summary["folds"], oof


@torch.no_grad()
def infer_subsets(model, rows, scans, device, batch_size):
    # One independent embedding per sequence and donor. Only recipient reports enter the readout.
    n = len(rows)
    x = scans.to(device).float()
    molecular = torch.tensor([r["features"] for r in rows], device=device)
    available = torch.ones((n, 5), dtype=torch.bool, device=device)
    active = torch.ones(n, dtype=torch.bool, device=device)
    own = GradeEvidence(x, molecular, available, active)
    if not compile_grade(own)["active"].all():
        raise ValueError("External report does not activate the locked grade rule")
    encoded = torch.cat([model.encoder(batch.flatten(0, 1).unsqueeze(1)).view(len(batch), 4, -1)
                         for batch in x.split(batch_size)])
    recipient, donor = np.indices((n, n)).reshape(2, -1)
    i = torch.as_tensor(recipient, device=device)
    j = torch.as_tensor(donor, device=device)
    # The compiler reads batch length only; no N-by-N MRI tensor is needed.
    evidence = GradeEvidence(encoded[j], molecular[i], available[i], active[i])
    prob, raw = model.readout(evidence, encoded[j], model.masks[None].expand(n*n, -1, -1), return_raw=True)
    q = grade3(prob)
    if np.ptp(q[:, 0].reshape(n, n), axis=1).max() > 1e-6:
        raise ValueError("Report prediction changed under donor exchange")
    raw_p4 = raw[:, :, 2].cpu().numpy()
    if not np.isfinite(raw_p4).all() or np.ptp(raw_p4.reshape(n, -1), axis=1).max() > 1e-6:
        raise ValueError("Pre-projection Grade 4 probability changed under MRI exchange")
    return own, recipient, donor, q, prob[:, :, 2].cpu().numpy(), raw_p4


@torch.no_grad()
def infer(model, policy, rows, scans, checkpoint, device, batch_size):
    own, recipient, donor, q, p4, raw_p4 = infer_subsets(model, rows, scans, device, batch_size)
    x, molecular, available, active = own.images, own.molecular, own.available, own.active
    n = len(rows)
    first = 1 << policy["first"]
    second = choose_second(policy, q[:, 0], q[:, first])
    selected = first | (1 << second)
    pair_index = np.arange(n*n)
    # Audit the own-image paths through the actual two-stage reader.
    independent = [route(model, GradeEvidence(x[sl], molecular[sl], available[sl], active[sl]), policy)
                   for sl in np.array_split(np.arange(n), (n+batch_size-1)//batch_size)]
    diagonal = np.arange(n) * (n+1)
    decisions = np.concatenate([r[0] for r in independent])
    replay = np.concatenate([r[1] for r in independent])
    predicted = np.column_stack([q[:, 0], q[:, first], q[pair_index, selected]])
    err = float(np.abs(predicted[diagonal]-replay).max())
    if err > 1e-5 or not np.array_equal(decisions, second[diagonal]):
        raise ValueError(f"Sequential replay mismatch at checkpoint {checkpoint}, error={err}")
    ids = np.array([r["subject_id"] for r in rows])
    frames = []
    for name, mask in {**FIXED, "adaptive": selected}.items():
        frames.append(pd.DataFrame(dict(subject_id=ids[recipient], image_subject_id=ids[donor],
                                        checkpoint=checkpoint, model=name, mask=mask,
                                        p3=q[pair_index, mask], p4=p4[pair_index, mask],
                                        raw_p4=raw_p4[pair_index, mask], first_mask=first,
                                        p_first=q[:, first])))
    return pd.concat(frames, ignore_index=True), err


def write_results(results, output):
    lines = [f"# Frozen UTSW sequence transfer ({results['mode']})", "",
             "Primary contrasts use raw five-fit mean probabilities in the main run. Positive matching favors own MRI.",
             "Adaptive cost counts the union of sequences across checkpoints."]
    for name, cohort in results["cohorts"].items():
        for mode, section in cohort["all"].items():
            lines += ["", f"## {name} / {mode} (n={section['n']})", "",
                      "| Model | Mean sequences | Own Brier | Donor Brier | Matching [95% CI] | G2 | G3 |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for key, m in section["models"].items():
                lo, hi = m["matching"]["ci95"]
                cost = cohort["mean_sequences"][key]
                lines.append(f"| {key} | {cost:.2f} | {m['own']['estimate']:.5f} | {m['donor']:.5f} | "
                             f"{m['matching']['estimate']:+.5f} [{lo:+.5f}, {hi:+.5f}] | "
                             f"{m['by_grade']['2']['estimate']:.5f} | {m['by_grade']['3']['estimate']:.5f} |")
            lines += ["", "| Contrast | Estimate | 95% CI |", "|---|---:|---:|"]
            for key, m in section["differences"].items():
                lo, hi = m["ci95"]
                lines.append(f"| {key} | {m['estimate']:+.5f} | [{lo:+.5f}, {hi:+.5f}] |")
    (output / "results.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    save_json(output / "summary.json", results)


def run(args):
    seed_all()
    torch.backends.cudnn.allow_tf32 = False
    folds, records, oof = source_files(args.source, args.smoke)
    offsets = calibration(oof) if oof.is_grade3.nunique() == 2 else {**dict.fromkeys(FIXED, 0.), "adaptive": 0.}
    bundle = load_bundle(args.inputs)
    args.output.mkdir(parents=True, exist_ok=True)
    reps = 100 if args.smoke else 10_000
    files = ["summary.json", "oof_predictions.csv"] + [f"fold{k}_shared.pt" for k in folds]
    result = dict(mode="smoke" if args.smoke else "main", folds=folds, bootstrap=reps,
                  input_sha256=digest(args.inputs), source_sha256={f:digest(args.source/f) for f in files},
                  calibration_logit_offsets=offsets, cohorts={})
    for name, (rows, images) in bundle.items():
        folder = args.output / name
        folder.mkdir(exist_ok=True)
        frames, errors = [], []
        for k in folds:
            model = SequenceGrade()
            model.load_state_dict(torch.load(args.source / f"fold{k}_shared.pt", map_location="cpu", weights_only=True))
            frame, err = infer(model.to(args.device).eval(), records[k]["policy"], rows, images, k,
                               args.device, args.batch_size)
            frames.append(frame)
            errors.append(err)
            print(f"{name} fold={k} n={len(rows)} replay_error={err:.3g}")
        checkpoints = pd.concat(frames, ignore_index=True)
        combined = ensemble(checkpoints, rows, folds)
        own = combined[combined.subject_id == combined.image_subject_id]
        stats, pairs, patients = analyze(combined, rows, offsets, reps)
        stats.update(max_replay_error=max(errors), max_projected_p4=float(checkpoints.p4.max()),
                     mean_sequences=own.groupby("model").sequence_count.mean().to_dict(),
                     adaptive_sequence_counts=own[own.model=="adaptive"].sequence_count.value_counts().to_dict())
        result["cohorts"][name] = stats
        atomic_csv(checkpoints, folder / "checkpoints.csv")
        atomic_csv(pairs, folder / "pair_predictions.csv")
        atomic_csv(patients, folder / "patient_results.csv")
    write_results(result, args.output)
    print(f"Complete: {args.output / 'summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "source", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
