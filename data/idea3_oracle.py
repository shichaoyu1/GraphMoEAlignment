"""Read only T2 and report features for the routing diagnostics."""
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from glioma.data.idea3 import fixed_view
from glioma.data.idea3_sequence_external import load_bundle
from glioma.data.utsw_authority import cohort
from glioma.data.utsw_dataset import find_modality_file


def load_visible(metadata, data_root, source, bundle, patients):
    rows = {r["subject_id"]: r for r in cohort(metadata) if r["active"]}
    scans = {}
    for sid in patients:
        cache = source / "cache" / f"{sid}.npz"
        if cache.is_file() and cache.stat().st_size:
            with np.load(cache) as data:
                scans[sid] = data["images"][2].copy()
        else:
            path = find_modality_file(str(Path(data_root)/sid), "t2", prefer_registered=True)
            scans[sid] = fixed_view([nib.load(path)])[0]
    for roster, images in load_bundle(bundle).values():
        for row, image in zip(roster, images):
            sid = row["subject_id"]
            rows[sid] = row
            scans[sid] = image[2].numpy().copy()
    return rows, scans


def descriptors(scan):
    x = scan.astype(float)
    positive = x[x > 0]
    return [positive.size / x.size, positive.mean(), positive.std(),
            *np.quantile(positive, [.1, .5, .9]),
            *(np.abs(np.diff(x, axis=i)).mean() for i in range(3))]


@torch.no_grad()
def encode_t2(model, scans, ids, device):
    x = torch.from_numpy(np.stack([scans[sid] for sid in ids])).float()
    return torch.cat([model.encoder(batch[:, None].to(device)).cpu() for batch in x.split(8)]).numpy()
