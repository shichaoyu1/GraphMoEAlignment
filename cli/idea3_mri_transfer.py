"""Run the three-cohort MRI risk study from completed prediction archives on CPU."""

import argparse
import json
from pathlib import Path

import pandas as pd

from glioma.cli.idea3_anchor import atomic_csv
from glioma.cli.utsw_authority import save_json
from glioma.eval.idea3_mri_mix import frozen_probabilities, summarize
from glioma.eval.idea3_mri_transfer import PAIR, cap_experiment, risk_diagnostics, transfer_predictions
from glioma.eval.idea3_role_transition import paired_effect
from glioma.eval.idea3_rule_mri_swap import PATIENT_KEYS, validate_pairs
from glioma.objectives.idea3_mri_mix import fit_development


def plot_risks(summary, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 5.8), constrained_layout=True)
    axes = fig.subplots(2, 3, sharex=True)
    for column, (name, study) in enumerate(summary.items()):
        axes[0, column].set_title(f"{name}  (n={study['n_patients']})", fontweight="bold")
        for row, key in enumerate(("own_brier", "swap_minus_report")):
            ax = axes[row, column]
            if row:
                ax.axhline(0, color=".45", ls="--", lw=1)
            for method, color, marker in (("constant", "#28628a", "o"), ("adaptive", "#b64824", "s"),
                                           ("free_constant", "#098471", "^")):
                series = [methods[method][key] for methods in study["risks"].values()]
                ax.plot([s["estimate"] for s in series], color=color, marker=marker, label=method)
                if method == "adaptive":
                    low, high = zip(*(s["ci95"] for s in series))
                    ax.fill_between(range(4), low, high, color=color, alpha=.12)
            ax.set_xticks(range(4), ["0", ".01", ".02", "None"])
            ax.grid(axis="y", alpha=.2)
            ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].set_ylabel("Own MRI Brier")
    axes[1, 0].set_ylabel("Swap Brier minus report")
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel("UTSW development budget    /    Shading: paired patient 95% CI for adaptive mixture", fontsize=10)
    fig.savefig(path, dpi=155)


def read_json(path):
    return json.loads((path / "summary.json").read_text(encoding="utf-8"))


def external(path, study, cohort, n):
    meta = read_json(path)
    hashes = [study["folds"][str(k)]["residual_sha256"] for k in range(5)]
    if (meta["study_mode"] != "full" or meta["state"] != "A" or meta["residual_sha256"] != hashes
            or meta["authority_manifest_sha256"] != study["manifest_sha256"] or meta["n_patients"] != n):
        raise ValueError(f"Unexpected cohort or checkpoint provenance in {path}")
    raw = pd.read_csv(path / "checkpoint_predictions.csv", dtype={key: str for key in PAIR})
    raw = raw.rename(columns={"checkpoint_fold": "fold"})
    records = raw[["subject_id", "label"]].drop_duplicates()
    if len(records) != n:
        raise ValueError(f"Inconsistent external IDs or grades in {path}")
    validate_pairs(raw, {k: records.subject_id.tolist() for k in range(5)})
    parts = [frozen_probabilities(frame, records.to_dict("records"), k)[0] for k, frame in raw.groupby("fold")]
    wide = pd.concat(parts, ignore_index=True)
    scores = transfer_predictions(wide, study).assign(fold=cohort)
    # The original external controls averaged projected vectors, then normalized.
    # For a fitted mixture each checkpoint already outputs the simplex (1-q, q).
    averaged = raw.groupby([*PAIR, "label", "condition", "model"], as_index=False)[["p2", "p3"]].mean()
    averaged["q"] = averaged.p3 / (averaged.p2 + averaged.p3)
    final = averaged.pivot(index=[*PAIR, "label", "condition"], columns="model", values="q").reset_index()
    final["fold"] = cohort
    baseline = final.set_index(PAIR)
    keys = pd.MultiIndex.from_frame(scores[PAIR])
    scores["report_p3"] = baseline.molecular_projected.reindex(keys).to_numpy()
    for method, source in (("report_only", "molecular_projected"), ("read_only_full", "read_only_residual"),
                           ("free_full", "learned_joint"), ("acf_full", "acf")):
        selected = scores.method.eq(method)
        scores.loc[selected, "p3"] = baseline[source].reindex(keys[selected]).to_numpy()
    scores["brier"] = (scores.p3 - scores.label)**2
    scores["brier_minus_report"] = scores.brier - (scores.report_p3 - scores.label)**2
    return scores, final


def verify_development(wide, study):
    for k in range(5):
        fold = wide[wide.fold.eq(k)]
        dev = fold[fold.split.eq("development")]
        test = fold[fold.split.eq("outer")]
        if (not dev.patient_fold.eq((k+1) % 5).all() or not test.patient_fold.eq(k).all()
                or set(dev.subject_id) & set(test.subject_id)):
            raise ValueError(f"Incorrect development split for checkpoint {k}")
        fits = fit_development(dev)
        saved = [f for f in study["fitted_parameters"] if f["fold"] == k]
        for records in (fits, saved):
            if len(records) != 16:
                raise ValueError("Expected all four budgets and four mixtures")
        keys = ["method", "budget"]
        fitted, archived = [pd.DataFrame(records).set_index(keys).sort_index() for records in (fits, saved)]
        pd.testing.assert_frame_equal(fitted, archived[fitted.columns], atol=1e-8, rtol=1e-8)


def evaluate(scores, wide, meta):
    patients, metrics = summarize(scores, 10_000)
    reference = meta["models"] if "models" in meta else meta["risks"]["0"]
    for name, source in (("report_only", "molecular_projected"), ("read_only_full", "read_only_residual"),
                         ("free_full", "learned_joint"), ("acf_full", "acf")):
        for metric, external_name in (("own_brier", "own_brier"), ("swap_brier", "donor_brier")):
            expected = reference[source][external_name] if "models" in meta else reference[name][metric]["estimate"]
            if abs(metrics["risks"]["0"][name][metric]["estimate"] - expected) > 1e-10:
                raise ValueError(f"Failed to recover {name} {metric} from frozen probabilities")
    zero = patients[patients.budget.eq("0")]
    for column in ("own_brier", "swap_brier"):
        matrix = zero.pivot(index=PATIENT_KEYS, columns="method", values=column)
        metrics["primary"]["free_constant_minus_adaptive_" + column] = paired_effect(matrix.free_constant - matrix.adaptive)
    metrics["n_swaps"] = int(wide.condition.eq("donor").sum())
    metrics["pointwise"], cap_pairs = cap_experiment(wide)
    return metrics, patients, cap_pairs


def run(mix, waw, tcga, output):
    study = read_json(mix)
    if study["study_mode"] != "full" or study["n_patients"] != 58:
        raise ValueError("Expected the full UTSW mixture study")
    output.mkdir(parents=True, exist_ok=False)
    frozen = pd.read_csv(mix / "frozen_pairs.csv")
    verify_development(frozen, study)
    atomic_csv(pd.DataFrame(risk_diagnostics(frozen)), output / "risk_diagnostics.csv")
    summary, curve = {}, []
    for cohort, path, n in (("UTSW", mix, 58), ("WAW", waw, 23), ("TCGA", tcga, 13)):
        meta = read_json(path)
        if cohort == "UTSW":
            scores = pd.read_csv(mix / "oof_predictions.csv", dtype={"budget": str})
            wide = frozen[frozen.split.eq("outer")]
        else:
            scores, wide = external(path, study, cohort, n)
            atomic_csv(scores, output / f"{cohort}_transferred.csv")
        metrics, patients, cap_pairs = evaluate(scores, wide, meta)
        if metrics["n_patients"] != n:
            raise ValueError(f"Incomplete {cohort} predictions")
        summary[cohort] = metrics
        atomic_csv(patients, output / f"{cohort}_patients.csv")
        atomic_csv(cap_pairs, output / f"{cohort}_pointwise.csv")
        for budget, methods in metrics["risks"].items():
            for method, values in methods.items():
                curve.append(dict(cohort=cohort, budget=budget, method=method,
                                  **{k: v["estimate"] for k, v in values.items()}))
        print(f"{cohort}: {n} recipients, {metrics['n_swaps']} swaps, primary={metrics['primary']['supported']}")
    atomic_csv(pd.DataFrame(curve), output / "risk_curves.csv")
    plot_risks(summary, output / "risk_curves.png")
    save_json(output / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("mix", "waw", "tcga", "output"):
        parser.add_argument("--" + argument, type=Path, required=True)
    run(**vars(parser.parse_args()))
