"""Frozen 15-member ResNet1d ensemble from Jidling et al. (2023), Zenodo 10.5281/zenodo.7371624."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG_SRC = os.path.join(HERE, "..", "..", "external", "src", "ecg-chagas")


def _resnet_cls():
    sys.path.insert(0, os.path.abspath(ORIG_SRC))
    from resnet import ResNet1d  # original architecture, unmodified

    return ResNet1d


def find_member_dirs(models_root: str) -> list[str]:
    dirs = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(models_root, "**", "model.pth"), recursive=True)
                   if os.path.exists(os.path.join(os.path.dirname(p), "config.json"))})
    return dirs


def sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def load_member(mdir: str, device="cpu") -> nn.Module:
    ResNet1d = _resnet_cls()
    with open(os.path.join(mdir, "config.json")) as f:
        cfg = json.load(f)
    model = ResNet1d(input_dim=(12, cfg["seq_length"]),
                     blocks_dim=list(zip(cfg["net_filter_size"], cfg["net_seq_lengh"])),
                     n_classes=1, kernel_size=cfg["kernel_size"], dropout_rate=cfg["dropout_rate"])
    try:
        ckpt = torch.load(os.path.join(mdir, "model.pth"), map_location="cpu", weights_only=True)
    except Exception:  # older pickles with non-tensor metadata
        ckpt = torch.load(os.path.join(mdir, "model.pth"), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device)


class Ensemble(nn.Module):
    """p(x) = mean_j sigmoid(z_j(x)). Returns shape (N,)."""

    def __init__(self, members: list[nn.Module]):
        super().__init__()
        self.members = nn.ModuleList(members)

    def logits(self, x: torch.Tensor) -> torch.Tensor:  # (N, M)
        return torch.cat([m(x) for m in self.members], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(x)).mean(dim=1)


class ClassScore(nn.Module):
    """s_c(x) = c p(x) + (1-c)(1-p(x)) for a fixed class c in {0,1}."""

    def __init__(self, ens: Ensemble, c: int):
        super().__init__()
        self.ens, self.c = ens, int(c)

    def forward(self, x):
        p = self.ens(x)
        return p if self.c == 1 else 1.0 - p


def load_ensemble(models_root: str, device="cpu", variant: str | None = "all") -> tuple[Ensemble, list[str]]:
    """variant='all' = trained on all Chagas positives (main model, ccc_train=False in run_code.py);
    'ccc' = trained on chronic Chagas cardiomyopathy positives only. None = every member found."""
    dirs = find_member_dirs(models_root)
    if variant is not None and any(os.path.basename(d) == variant for d in dirs):
        dirs = [d for d in dirs if os.path.basename(d) == variant]
    if not dirs:
        raise FileNotFoundError(f"No member (config.json + model.pth) under {models_root}")
    ens = Ensemble([load_member(d, device) for d in dirs]).to(device).eval()
    return ens, dirs
