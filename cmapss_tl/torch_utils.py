"""Outils PyTorch communs aux notebooks des modèles (importés seulement si PyTorch est installé)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .windowing import WindowSet


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Fixe les graines de Python, NumPy et PyTorch (CPU et GPU).

    Avec ``deterministic=True``, PyTorch utilise des noyaux déterministes ; les opérations
    qui n'en ont pas émettent un avertissement au lieu de varier en silence. La
    reproductibilité exacte n'est garantie qu'à matériel et versions de bibliothèques égaux.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def make_loader(
    ws: WindowSet,
    batch_size: int = 256,
    shuffle: bool = False,
    seed: int | None = None,
    target_scale: float = 1.0,
    drop_last: bool = False,
) -> DataLoader:
    """DataLoader qui renvoie ``(x, y)``, avec ``x`` de forme ``(B, T, F)`` et ``y`` de forme ``(B,)``.

    ``target_scale`` divise les cibles (p. ex. passer ``rul_cap`` pour entraîner sur
    RUL / 125, dans [0, 1]) ; :func:`predict` annule cette division sur les prédictions.
    Donner ``seed`` avec ``shuffle=True`` rend l'ordre des lots reproductible.
    """
    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(ws.X, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(ws.y / target_scale, dtype=np.float32)),
    )
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=generator, drop_last=drop_last)


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    ws: WindowSet | np.ndarray,
    target_scale: float = 1.0,
    batch_size: int = 1024,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Prédictions en cycles, sous forme de tableau NumPy ``(N,)``, modèle en mode évaluation.

    ``target_scale`` doit être celui de l'entraînement (les prédictions sont multipliées
    par lui). Le mode entraînement/évaluation du modèle est restauré ensuite.
    """
    X = ws.X if isinstance(ws, WindowSet) else np.asarray(ws)
    if device is None:
        device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    out = []
    for start in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[start:start + batch_size], dtype=torch.float32, device=device)
        out.append(model(xb).reshape(-1).float().cpu())
    model.train(was_training)
    preds = torch.cat(out).numpy() if out else np.empty(0, dtype=np.float32)
    return preds * target_scale
