"""Repeat the shared 16-mask training on the locked splits, then run the main analysis."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from glioma.cli.idea3_anchor import atomic_csv
from glioma.cli.idea3_main import run
from glioma.cli.idea3_sequence import fit, prepare
from glioma.cli.idea3_sequence_external import digest
from glioma.cli.idea3_sequence_swap import infer_fold, utsw_images
from glioma.cli.utsw_authority import save_json, seed_all
from glioma.data.idea3_sequence_external import load_bundle
from glioma.eval.idea3_sequence import NAMES
from glioma.eval.idea3_sequence_swap import PROBS, average_fits


def train_seed(args, base, splits, external, hashes):
    folder = args.output / f"seed{base}"
    folder.mkdir()
    folds = list(range(len(splits)))
    training, blocks = [], []
    fits = {name: [] for name in ("UTSW", *external)}
    for k, (train, dev, test) in enumerate(splits):
        print(f"Training seed={base + k} fold={k} train={len(train)} dev={len(dev)} test={len(test)}")
        model, q, history = fit(args, k, train, dev, dedicated=False, seed=base + k)
        # The existing fitter reads the one shared cache at args.output/cache.
        weight = args.output / f"fold{k}_shared.pt"
        checkpoint = weight.replace(folder / weight.name)
        training.append(dict(fold=k, seed=base + k, train_n=len(train), dev_n=len(dev),
                             test_n=len(test), checkpoint_sha256=digest(checkpoint), **history))
        atomic_csv(pd.DataFrame(q, columns=PROBS).assign(
            subject_id=[r["subject_id"] for r in dev], is_grade3=[r["label"] for r in dev]),
            folder / f"fold{k}_dev.csv")
        scans = utsw_images(test, args.output, args.data_root)
        part = infer_fold(model.eval(), test, scans, k, args)
        fits["UTSW"].append(part)
        blocks.append(average_fits(part, test, [k], k))
        for name, (patients, images) in external.items():
            fits[name].append(infer_fold(model, patients, images, k, args))

    for name, parts in fits.items():
        target = folder / name
        target.mkdir()
        checkpoints = pd.concat(parts, ignore_index=True)
        wide = (pd.concat(blocks, ignore_index=True) if name == "UTSW" else
                average_fits(checkpoints, external[name][0], folds, "external"))
        atomic_csv(checkpoints, target / "checkpoints.csv")
        atomic_csv(wide, target / "pair_predictions.csv")
        print(f"seed_base={base} {name} patients={wide.subject_id.nunique()} pairs_including_own={len(wide)}")
    save_json(folder / "summary.json", dict(
        mode="smoke" if args.smoke else "main", folds=folds, masks=NAMES, seed_base=base,
        epochs=args.epochs, batch_size=args.batch_size, training=training, **hashes))
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-root", "metadata", "inputs", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--swap", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.epochs = 1 if args.smoke else 25
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the AutoDL PyTorch environment.")
    hashes = dict(metadata_sha256=digest(args.metadata), input_sha256=digest(args.inputs))
    sources = {}
    if not args.smoke:
        if args.swap is None:
            parser.error("--swap must point to the original five-fold exchange run")
        archive = json.loads((args.swap / "summary.json").read_text(encoding="utf8"))
        if (archive["mode"] != "main" or archive["folds"] != list(range(5)) or archive["masks"] != NAMES
                or any(archive[key] != value for key, value in hashes.items())):
            raise ValueError("Expected the original five-fold exchange with matching UTSW and external inputs")
        sources[101] = args.swap
    seed_all()
    torch.backends.cudnn.allow_tf32 = False
    external = load_bundle(args.inputs)
    splits = prepare(args)
    for base in ((201,) if args.smoke else (201, 301)):
        sources[base] = train_seed(args, base, splits, external, hashes)
    run(sources, args.metadata, args.inputs, args.output, smoke=args.smoke)


if __name__ == "__main__":
    main()
