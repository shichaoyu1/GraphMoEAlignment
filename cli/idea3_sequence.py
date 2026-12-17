"""Train the UTSW fixed-view sequence-budget experiment and audit its OOF routes."""

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from glioma.cli.idea3_anchor import atomic_csv
from glioma.cli.utsw_authority import loader, save_json, seed_all
from glioma.data.idea3 import image_sources, prepare_images
from glioma.data.utsw_authority import RULE_VERSION, cohort, evidence_from_batch, fixed_folds
from glioma.eval.idea3_rule_mri_swap import EXPECTED_FOLD_SIZES, VIOLATION_TOLERANCE
from glioma.eval.idea3_sequence import choose_second, fit_policy, score, summarize
from glioma.models.idea3_sequence import SequenceGrade


def partitions(rows, folds, fold, smoke):
    train, dev, test = [], [], []
    for row in rows:
        k = folds[row["subject_id"]]
        if k not in (fold, (fold + 1) % 5):
            train.append(row)
        elif row["active"]:
            (test if k == fold else dev).append(row)
    if smoke:
        train = ([r for r in train if r["active"]][:3] +
                 [r for r in train if not r["active"]][:5])
        return train, dev[:3], test[:3]
    return train, dev, test


def prepare(args):
    rows = [r for r in cohort(args.metadata) if r["label"] is not None]
    folds = fixed_folds(rows)
    sizes = tuple(sum(r["active"] and folds[r["subject_id"]] == k for r in rows) for k in range(5))
    if len(rows) != 618 or sizes != EXPECTED_FOLD_SIZES or any(r["reference_conflict"] for r in rows):
        raise ValueError(f"UTSW protocol mismatch: {len(rows)} labeled, {sizes} active by fold")
    splits = [partitions(rows, folds, k, args.smoke) for k in range(1 if args.smoke else 5)]
    needed = {r["subject_id"] for split in splits for group in split for r in group}
    cache = args.output / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    signatures = {}
    for i, sid in enumerate(sorted(needed), 1):
        paths, volumes, _ = image_sources(args.data_root / sid)
        signatures[sid] = prepare_images(paths, volumes, cache / f"{sid}.npz")
        if i == 1 or i % 20 == 0 or i == len(needed):
            print(f"Fixed-view cache {i}/{len(needed)}")
    save_json(args.output / "manifest.json", dict(
        rule=RULE_VERSION, folds=folds, signatures=signatures, active_sizes=sizes,
        metadata_sha256=hashlib.sha256(args.metadata.read_bytes()).hexdigest(),
        splits=[{name: [r["subject_id"] for r in group]
                 for name, group in zip(("train", "development", "test"), split)} for split in splits],
        epochs=args.epochs, batch_size=args.batch_size, smoke=args.smoke, torch=torch.__version__))
    return splits


def evidence(batch, device):
    inputs = evidence_from_batch(batch, device)
    inputs.images = inputs.images.float()
    return inputs


def grade3(prob):
    if not torch.isfinite(prob).all() or prob[..., 2].max() > VIOLATION_TOLERANCE:
        raise ValueError("Invalid active-case probabilities or Grade 4 leakage")
    return prob[..., 1].cpu().numpy().astype(float)


@torch.no_grad()
def predict(model, batches, device, dedicated=False):
    model.eval()
    return np.concatenate([grade3(model(evidence(batch, device), dedicated)) for batch in batches])


def fit(args, fold, train, dev, dedicated, *, seed=None):
    seed_all(101 + fold if seed is None else seed)
    tag = "dedicated" if dedicated else "shared"
    model = SequenceGrade().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    batches = loader(train, args.output, train=True, batch_size=args.batch_size)
    validation = loader(dev, args.output, batch_size=args.batch_size)
    y = np.asarray([r["label"] for r in dev])
    best = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            prob = model(evidence(batch, args.device), dedicated)
            labels = batch["label"].to(args.device)[:, None, None].expand(-1, prob.shape[1], 1)
            loss = -prob.gather(-1, labels).clamp_min(1e-7).log().mean()
            loss.backward()
            optimizer.step()
        q = predict(model, validation, args.device, dedicated)
        risk = float(np.mean((q - y[:, None]) ** 2))
        history.append(risk)
        if risk < best:
            best, best_epoch, state, best_q = risk, epoch, deepcopy(model.state_dict()), q
        print(f"fold={fold} model={tag} epoch={epoch}/{args.epochs} dev_brier={risk:.6f}")
    model.load_state_dict(state)
    torch.save(model.cpu().state_dict(), args.output / f"fold{fold}_{tag}.pt")
    return model.to(args.device), best_q, dict(epoch=best_epoch, dev_brier=history)


@torch.no_grad()
def route(model, inputs, policy):
    first = torch.full((len(inputs.images), 1), policy["first"], device=inputs.images.device, dtype=torch.long)
    report = grade3(model.read_selected(inputs, first[:, :0]))
    once = grade3(model.read_selected(inputs, first))
    seconds = choose_second(policy, report, once)
    pair = torch.cat([first, torch.as_tensor(seconds, device=first.device)[:, None]], dim=1)
    twice = grade3(model.read_selected(inputs, pair))
    return seconds, np.column_stack([report, once, twice])


def run_fold(args, fold, train, dev, test):
    shared, q, history = fit(args, fold, train, dev, False)
    y = np.asarray([r["label"] for r in dev])
    policy = fit_policy(q, y)
    dedicated, _, full_history = fit(args, fold, train, dev, True)
    record = dict(policy=policy, shared=history, dedicated=full_history, seed=101 + fold,
                  train_n=len(train), dev_n=len(dev), test_n=len(test))
    save_json(args.output / f"fold{fold}_policy.json", record)
    atomic_csv(pd.DataFrame(q, columns=[f"p_mask{i}" for i in range(16)]).assign(
        subject_id=[r["subject_id"] for r in dev], is_grade3=y), args.output / f"fold{fold}_dev.csv")
    frames = []
    with torch.no_grad():
        for batch in loader(test, args.output, batch_size=args.batch_size):
            inputs = evidence(batch, args.device)
            seconds, sequential = route(shared, inputs, policy)
            all_q = grade3(shared(inputs))
            full_q = grade3(dedicated(inputs, True))[:, 0]
            frames.append(score(fold, batch["subject_id"], batch["label"].numpy(), all_q,
                                full_q, policy, seconds, sequential))
    frame = pd.concat(frames, ignore_index=True)
    atomic_csv(frame, args.output / f"fold{fold}_oof.csv")
    return frame, record


def write_results(out, report):
    lines = [f"# UTSW sequence budget ({report['mode']}, n={report['n']})",
             "", "| Method | Sequences (expected) | Brier | 95% CI |", "|---|---:|---:|---|"]
    for name, row in report["methods"].items():
        lo, hi = row["ci95"]
        lines.append(f"| {name} | {row['cost']} | {row['estimate']:.5f} | [{lo:.5f}, {hi:.5f}] |")
    lines += ["", "Positive differences favor the second method. Only the first contrast is primary.",
              "", "| Contrast | Difference | 95% CI |", "|---|---:|---|"]
    for name, row in report["differences"].items():
        lo, hi = row["ci95"]
        lines.append(f"| {name} | {row['estimate']:+.5f} | [{lo:+.5f}, {hi:+.5f}] |")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json(out / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "metadata", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.epochs = 1 if args.smoke else 25
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the AutoDL PyTorch environment.")
    seed_all()
    torch.backends.cudnn.allow_tf32 = False
    print(f"UTSW sequence study smoke={args.smoke} device={args.device} epochs={args.epochs}")
    splits = prepare(args)
    frames, records = [], []
    for fold, split in enumerate(splits):
        frame, record = run_fold(args, fold, *split)
        frames.append(frame)
        records.append(record)
    frame = pd.concat(frames, ignore_index=True)
    atomic_csv(frame, args.output / "oof_predictions.csv")
    report = summarize(frame, args.smoke)
    report["folds"] = records
    write_results(args.output, report)
    print(f"Complete: {args.output / 'summary.json'}")


if __name__ == "__main__":
    main()
