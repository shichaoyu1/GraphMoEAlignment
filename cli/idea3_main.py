"""Run the three-cohort rule-constrained grading benchmark on frozen MRI predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression

from glioma.cli.idea3_anchor import atomic_csv
from glioma.cli.idea3_sequence_external import digest
from glioma.cli.utsw_authority import save_json
from glioma.data.idea3_sequence_external import load_bundle
from glioma.data.utsw_authority import RULE_VERSION, cohort, fixed_folds
from glioma.eval.idea3_main import TARGET, audit_pairs, grade_effects, pair_losses, restrictions, summarize
from glioma.eval.idea3_rule_mri_swap import EXPECTED_FOLD_SIZES
from glioma.eval.idea3_sequence import NAMES
from glioma.eval.idea3_sequence_external import shifted
from glioma.eval.idea3_sequence_swap import offsets_from_utsw
from glioma.visualization.idea3_main import draw_main, write_results


def report_baseline(rosters, folds, smoke):
    """Independent binary report model on active patients in the same three training folds."""
    predictions = {name: {} for name in rosters}
    external = {name: [] for name in rosters if name != "UTSW"}
    patients = rosters["UTSW"]
    for k in range(1 if smoke else 5):
        train = [r for sid, r in patients.items() if folds[sid] not in (k, (k + 1) % 5)]
        model = LogisticRegression(C=1., solver="lbfgs", max_iter=2000)
        model.fit([r["features"][:-1] for r in train], [r["label"] for r in train])
        test = [sid for sid in patients if folds[sid] == k]
        p = model.predict_proba([patients[s]["features"][:-1] for s in test])[:, 1]
        predictions["UTSW"].update(zip(test, p))
        for name in external:
            x = [r["features"][:-1] for r in rosters[name].values()]
            external[name].append(model.predict_proba(x)[:, 1])
    for name, scores in external.items():
        predictions[name] = dict(zip(rosters[name], np.mean(scores, axis=0)))
    return predictions


def read_seed(folder, base, rosters, folds, baseline, inputs, smoke):
    manifest = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    if (manifest["mode"] != ("smoke" if smoke else "main") or manifest["masks"] != NAMES
            or manifest["folds"] != list(range(1 if smoke else 5))
            or manifest.get("seed_base", 101) != base or any(manifest[k] != v for k, v in inputs.items())):
        raise ValueError(f"Incompatible training or exchange archive: {folder}")
    audit = dict(summary_sha256=digest(folder / "summary.json"), cohorts={})
    results = {}
    for name, roster in rosters.items():
        path = folder / name / "pair_predictions.csv"
        frame = pd.read_csv(path, dtype={"subject_id": str, "image_subject_id": str}, float_precision="round_trip")
        assignment = folds if name == "UTSW" else dict.fromkeys(roster, "external")
        checks = audit_pairs(frame, roster, assignment)
        audit["cohorts"][name] = dict(pair_sha256=digest(path), **checks)
        if name == "UTSW":
            oof = frame[frame.subject_id.eq(frame.image_subject_id)].rename(columns={"label": "is_grade3"})
            offsets = {}
            if not smoke:
                offsets = manifest.get("external_logit_offsets") or offsets_from_utsw(oof)
                p = oof.subject_id.map(baseline[name])
                offsets["report_lr"] = brentq(lambda b: shifted(p, b).mean() - oof.is_grade3.mean(), -40., 40.)
                audit["external_offsets"] = offsets
        results[name, "raw"] = pair_losses(frame, baseline[name])
        if name != "UTSW" and not smoke:
            results[name, "utsw_calibrated"] = pair_losses(frame, baseline[name], offsets)
    return results, audit


def seed_effects(losses):
    diag = losses.index.get_level_values("subject_id") == losses.index.get_level_values("image_subject_id")
    own = losses[diag].mean()
    donor = losses[~diag].groupby(level=["fold", "subject_id"])[TARGET].mean().mean()
    return dict(own=float(own[TARGET]), matching=float(donor - own[TARGET]),
                vs_report=float(own.report - own[TARGET]), vs_lr=float(own.report_lr - own[TARGET]),
                vs_uniform2=float(own.uniform2 - own[TARGET]), vs_full=float(own[NAMES[15]] - own[TARGET]))


def run(sources, metadata, inputs, output, smoke=False):
    output.mkdir(parents=True, exist_ok=True)
    records = cohort(metadata)
    folds = fixed_folds(records)
    active = {r["subject_id"]: r for r in records if r["active"] and r["label"] is not None}
    if tuple(sum(folds[s] == k for s in active) for k in range(5)) != EXPECTED_FOLD_SIZES:
        raise ValueError("UTSW active cohort differs from the locked five folds")
    rosters = {"UTSW": active}
    for name, (rows, _) in load_bundle(inputs).items():
        rosters[name] = {r["subject_id"]: r for r in rows}
    baseline = report_baseline(rosters, folds, smoke)
    if smoke:
        test = [s for s in active if folds[s] == 0][:3]
        rosters["UTSW"] = {s: active[s] for s in test}
    atomic_csv(pd.DataFrame([
        dict(cohort=name, subject_id=sid, fold=folds[sid] if name == "UTSW" else "external",
             grade=row["label"] + 2, p_grade3=baseline[name][sid])
        for name, group in rosters.items() for sid, row in group.items()
    ]), output / "report_predictions.csv")
    hashes = dict(metadata_sha256=digest(metadata), input_sha256=digest(inputs))
    reps = 100 if smoke else 10_000
    report = dict(mode="smoke" if smoke else "main", rule=RULE_VERSION, seed_bases=list(sources),
                  primary=TARGET + " donor minus own Brier", bootstrap=reps, permutation_draws=reps,
                  aggregation="mean of seed-specific paired losses", inputs=hashes, audits={},
                  cohorts={k: {} for k in rosters}, per_seed=[])
    total = {}
    for base, folder in sources.items():
        results, audit = read_seed(folder, base, rosters, folds, baseline, hashes, smoke)
        report["audits"][str(base)] = audit
        for (name, mode), losses in results.items():
            report["per_seed"].append(dict(cohort=name, mode=mode, seed_base=base, **seed_effects(losses)))
            key = (name, mode)
            total[key] = total.get(key, 0.) + losses / len(sources)
    details = []
    for (name, mode), mean in total.items():
        for scope, keys in restrictions(mean.index, rosters[name]):
            section, table = summarize(mean, keys, reps)
            if section is None:
                continue
            table["grade"] = table.subject_id.map({sid: r["label"] + 2 for sid, r in rosters[name].items()})
            if scope == "all":
                section["by_grade"] = grade_effects(table, reps)
            report["cohorts"][name].setdefault(scope, {})[mode] = section
            details.append(table.assign(cohort=name, scope=scope, mode=mode))
            print(f"{name} {scope} {mode} n={len(table)} matching={table.matching.mean():+.5f} "
                  f"report_gain={(table.report - table.own).mean():+.5f}")
    atomic_csv(pd.concat(details, ignore_index=True), output / "patient_results.csv")
    atomic_csv(pd.DataFrame(report["per_seed"]), output / "seeds.csv")
    draw_main(report, output)
    write_results(report, output)
    save_json(output / "summary.json", report)
    print(f"Complete: {output / 'summary.json'}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("swap", "metadata", "inputs", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--replicas", type=Path, help="Completed training folder containing seed201 and seed301")
    args = parser.parse_args()
    sources = {101: args.swap}
    if args.replicas:
        sources.update({i: args.replicas / f"seed{i}" for i in (201, 301)})
    run(sources, args.metadata, args.inputs, args.output)
