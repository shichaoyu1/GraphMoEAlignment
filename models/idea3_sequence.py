"""Shared sequence encoder and a grade readout restricted to observed sequences."""

import torch
from torch import nn

from glioma.data.utsw_authority import FEATURE_DIM, compile_grade
from glioma.modules.authority_projection import project_allowed_simplex


class SequenceGrade(nn.Module):
    def __init__(self):
        super().__init__()
        # Independent 64-cube channels. GroupNorm never pools across patients or sequences.
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 8, 5, stride=2, padding=2), nn.GroupNorm(2, 8), nn.SiLU(),
            nn.Conv3d(8, 16, 3, stride=2, padding=1), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv3d(16, 24, 3, stride=2, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv3d(24, 16, 4, stride=4), nn.SiLU(), nn.Flatten(),
            nn.Linear(128, 16), nn.LayerNorm(16), nn.SiLU(),
        )
        self.report = nn.Sequential(nn.Linear(FEATURE_DIM - 1, 32), nn.SiLU())
        self.base = nn.Linear(32, 3)
        self.correction = nn.Sequential(nn.Linear(32 + 4 * 16 + 4, 64), nn.SiLU(), nn.Linear(64, 3))
        mask = torch.arange(16)[:, None].bitwise_and(1 << torch.arange(4)).ne(0)
        self.register_buffer("masks", mask)

    def readout(self, evidence, encoded, masks, *, return_raw=False):
        """Return [patient, subset, grade] probabilities. The scope bit is compiler-only."""
        rule = compile_grade(evidence)
        state = self.report(evidence.molecular[:, :-1]) * evidence.available[:, 4:5]
        state = state[:, None].expand(-1, masks.shape[1], -1)
        selected = encoded[:, None].masked_fill(~masks[..., None], 0)
        correction = self.correction(torch.cat([state, selected.flatten(2), masks.float()], dim=2))
        base = self.base(state)
        logits = base + correction * masks.any(-1, keepdim=True)
        report = base.softmax(-1)
        ratio = logits[..., :2].softmax(-1)
        protected = torch.cat([report[..., :2].sum(-1, keepdim=True) * ratio, report[..., 2:]], dim=-1)
        raw = torch.where(rule["active"][:, None, None], protected, logits.softmax(-1))
        allowed = rule["allowed"][:, None].expand_as(raw)
        projected = project_allowed_simplex(raw, allowed)
        return (projected, raw) if return_raw else projected

    def forward(self, evidence, full_only=False):
        images = evidence.images
        encoded = self.encoder(images.flatten(0, 1).unsqueeze(1)).reshape(len(images), 4, -1)
        masks = self.masks[-1:] if full_only else self.masks
        return self.readout(evidence, encoded, masks[None].expand(len(images), -1, -1))

    def read_selected(self, evidence, indices):
        """Encode only the requested channels for a sequential inference replay."""
        if indices.shape[1] == 0:
            encoded = evidence.images.new_zeros((len(indices), 4, 16))
            return self.readout(evidence, encoded, self.masks[:1][None].expand(len(indices), -1, -1))[:, 0]
        batch = torch.arange(len(indices), device=indices.device)[:, None]
        images = evidence.images[batch, indices]
        features = self.encoder(images.flatten(0, 1).unsqueeze(1))
        encoded = features.new_zeros((len(indices), 4, features.shape[-1]))
        encoded[batch, indices] = features.view(len(indices), indices.shape[1], -1)
        masks = torch.zeros((len(indices), 4), dtype=torch.bool, device=indices.device)
        masks.scatter_(1, indices, True)
        return self.readout(evidence, encoded, masks[:, None])[:, 0]
