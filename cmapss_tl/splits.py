"""Découpages par moteur : les fenêtres d'un même moteur ne sont jamais des deux côtés."""

from __future__ import annotations

import math

import numpy as np


def split_units(units, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sépare des numéros de moteurs en ``(train, val)`` ; ``ceil(val_fraction * n)`` vont en val.

    Utilise l'ancien ``np.random.RandomState``, dont NumPy garantit la séquence d'une
    version à l'autre : une même graine donne partout le même découpage. Pour une graine
    donnée, c'est le découpage de ``sklearn.model_selection.train_test_split``, ce qui
    conserve les moteurs de validation FD001 des anciens notebooks du projet (graine 42).
    """
    units = np.asarray(units)
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction doit être dans [0, 1).")
    n_val = math.ceil(val_fraction * len(units))
    perm = np.random.RandomState(seed).permutation(len(units))
    return np.sort(units[perm[n_val:]]), np.sort(units[perm[:n_val]])


def few_shot_units(pool, n: int, seed: int) -> np.ndarray:
    """Tire ``n`` moteurs dans ``pool``.

    À graine fixée, les tirages sont emboîtés : les moteurs tirés pour ``n = 2`` font
    partie de ceux tirés pour ``n = 5``, eux-mêmes inclus dans ceux tirés pour ``n = 10``.
    Une courbe d'apprentissage en fonction du budget cible ne fait donc qu'ajouter des
    données. Utiliser plusieurs graines pour moyenner sur les moteurs tirés.
    """
    pool = np.sort(np.asarray(pool))
    if not 0 <= n <= len(pool):
        raise ValueError(f"Impossible de tirer {n} moteurs dans un réservoir de {len(pool)}.")
    perm = np.random.RandomState(seed).permutation(len(pool))
    return np.sort(pool[perm[:n]])
