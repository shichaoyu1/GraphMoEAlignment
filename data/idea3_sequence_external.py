"""Pack the two locked external cohorts from original registered whole-volume MRI."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tarfile import open as open_tar
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import nibabel as nib
import numpy as np
import torch

from glioma.data.idea3 import fixed_view, same_grid, IMAGE_SIZE
from glioma.data.tcga_lgg_grade import prepare_tcga
from glioma.data.utsw_authority import features, rule_active
from glioma.data.utsw_dataset import MODALITIES
from glioma.data.waw_grade import CLINICAL, SCANS, SEQUENCES, cohort

GRID = dict(shape=[240, 240, 155], affine=[[-1, 0, 0, 0], [0, -1, 0, 239],
                                          [0, 0, 1, 0], [0, 0, 0, 1]])
COUNTS = {"WAW": 23, "TCGA": 13}


def pack(waw, brats, tcga, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if hashlib.md5((waw / CLINICAL).read_bytes()).hexdigest() != "7dd4f66797b768853898e77de76cda44":
        raise ValueError("Expected the original WAW v3 clinical table")
    # Reuse only the audited eligibility records. The legacy ROI files are discarded.
    with TemporaryDirectory(dir=output.parent) as tmp:
        rows, audit = prepare_tcga(tcga, Path(tmp), smoke=False)
    rosters = {"WAW": cohort(waw / CLINICAL), "TCGA": rows}
    tcga_files = {r["subject_id"]: r["files"] for r in audit["accepted"]}
    ids, arrays = [], {}
    with ZipFile(waw / SCANS) as scans, open_tar(brats, "r:") as tar:
        members = {m.name.lstrip("./"): m for m in tar if m.isfile()}
        for name, patients in rosters.items():
            for row in patients:
                sid = row["subject_id"]
                volumes, digests = [], {}
                for modality in MODALITIES:
                    if name == "WAW":
                        key = next(k for k, v in SEQUENCES.items() if v == modality)
                        raw = scans.read(f"gliomai_preop_scans_renamed/{sid}/{sid}_0_brain_{key}.nii.gz")
                    else:
                        info = tcga_files[sid][modality]
                        with tar.extractfile(members[info["member"]]) as stream:
                            raw = stream.read()
                    digest = hashlib.sha256(raw).hexdigest()
                    if name == "TCGA" and digest != info["sha256"]:
                        raise ValueError(f"BraTS hash mismatch for {sid} {modality}")
                    digests[modality] = digest
                    vol = nib.Nifti1Image.from_bytes(gzip.decompress(raw))
                    if not same_grid(vol, GRID):
                        raise ValueError(f"Unexpected registered grid for {sid} {modality}")
                    volumes.append(vol)
                arrays[sid] = fixed_view(volumes)
                ids.append(dict(**row, cohort=name, source_sha256=digests))
                print(f"Accepted {len(ids)}/36 {name} {sid}")
    metadata = dict(rows=ids, modalities=MODALITIES, grid=GRID, version="sequence_external_v1")
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, metadata=json.dumps(metadata), **arrays)
    temporary.replace(output)
    print(f"Packed {output} sha256={hashlib.sha256(output.read_bytes()).hexdigest()}")


def load_bundle(path):
    cohorts = {}
    with np.load(path, allow_pickle=False) as bundle:
        meta = json.loads(str(bundle["metadata"]))
        if (meta["version"] != "sequence_external_v1" or tuple(meta["modalities"]) != MODALITIES
                or meta["grid"] != GRID):
            raise ValueError("Incompatible fixed-view inputs")
        for name, n in COUNTS.items():
            rows = [r for r in meta["rows"] if r["cohort"] == name]
            if len({r["subject_id"] for r in rows}) != n or len(rows) != n:
                raise ValueError(f"Expected {n} different {name} patients")
            for r in rows:
                if not rule_active(r["record"]) or r["features"] != features(r["record"]) or r["label"] not in (0, 1):
                    raise ValueError(f"Invalid external evidence for {r['subject_id']}")
            x = np.stack([bundle[r["subject_id"]] for r in rows])
            if x.shape != (n, 4, IMAGE_SIZE, IMAGE_SIZE, IMAGE_SIZE) or not np.isfinite(x).all():
                raise ValueError("Expected finite fixed-view images")
            cohorts[name] = (rows, torch.from_numpy(x))
    return cohorts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("waw", "brats", "tcga", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    torch.set_num_threads(3)
    pack(**vars(parser.parse_args()))
