"""Attribution des conditions de vol et normalisation des variables."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from .constants import (
    CONDITION_TOLERANCE,
    N_CONDITIONS,
    OPERATING_CONDITIONS,
    SETTING_COLS,
    SETTING_SCALE,
)

NormalizationMode = Literal["condition", "global", "none"]


def assign_conditions(df: pd.DataFrame) -> np.ndarray:
    """Associe chaque ligne à l'une des six conditions de vol fixes (numéros 0 à 5).

    Prend le centroïde connu le plus proche, la distance étant mesurée après division de
    chaque réglage par son étendue. Rien n'est ajusté : un même numéro désigne la même
    condition de vol dans tous les jeux, et rien n'est appris sur les données de test.
    """
    settings = df[SETTING_COLS].to_numpy(dtype=np.float64)
    centroids = np.asarray(OPERATING_CONDITIONS, dtype=np.float64)
    scale = np.asarray(SETTING_SCALE, dtype=np.float64)
    dist = np.abs((settings[:, None, :] - centroids[None, :, :]) / scale).max(axis=2)
    cond = dist.argmin(axis=1)
    worst = dist[np.arange(len(cond)), cond].max(initial=0.0)
    if worst > CONDITION_TOLERANCE:
        raise ValueError(
            f"Les réglages ne correspondent à aucune condition C-MAPSS connue "
            f"(plus grande distance normalisée {worst:.3f} > {CONDITION_TOLERANCE})."
        )
    return cond.astype(np.int8)


class Normalizer:
    """Normalisation z-score des variables, globale ou par condition de vol.

    À ajuster sur les moteurs d'entraînement uniquement. ``mode="condition"`` retire les
    grands décalages que les six conditions de vol provoquent dans FD002/FD004 et laisse
    apparaître la tendance de dégradation ; avec une seule condition (FD001/FD003), il
    équivaut à ``mode="global"``.

    Les statistiques utilisent l'écart-type de population (ddof=0), comme le
    ``StandardScaler`` de scikit-learn. Une variable constante dans les données
    d'ajustement est seulement centrée.

    Paramètres
    ----------
    mode:
        ``"condition"``, ``"global"`` ou ``"none"``.
    feature_cols:
        Colonnes à normaliser ; les autres colonnes ne sont pas modifiées.
    """

    def __init__(self, mode: NormalizationMode, feature_cols: list[str], eps: float = 1e-8):
        if mode not in ("condition", "global", "none"):
            raise ValueError(f"Mode de normalisation inconnu {mode!r}.")
        self.mode = mode
        self.feature_cols = list(feature_cols)
        self.eps = eps
        self.mean_: np.ndarray | None = None  # (n_conditions, n_variables), NaN si jamais vue
        self.std_: np.ndarray | None = None
        self.counts_: np.ndarray | None = None  # lignes vues par condition

    def fit(self, df: pd.DataFrame) -> "Normalizer":
        values = df[self.feature_cols].to_numpy(dtype=np.float64)
        groups = self._groups(df)
        n_groups = N_CONDITIONS if self.mode == "condition" else 1
        n_feat = len(self.feature_cols)
        self.mean_ = np.full((n_groups, n_feat), np.nan)
        self.std_ = np.full((n_groups, n_feat), np.nan)
        self.counts_ = np.bincount(groups, minlength=n_groups)
        for g in range(n_groups):
            rows = values[groups == g]
            if len(rows) == 0:
                continue
            std = rows.std(axis=0)
            self.mean_[g] = rows.mean(axis=0)
            self.std_[g] = np.where(std < self.eps, 1.0, std)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.mode == "none":
            return df.copy()
        if self.mean_ is None:
            raise RuntimeError("Appeler fit() avant transform().")
        groups = self._groups(df)
        missing = sorted(int(c) for c in set(np.unique(groups)) - set(np.flatnonzero(self.counts_)))
        if missing:
            raise ValueError(
                f"Condition(s) de vol {missing} présente(s) dans les données mais absente(s) des "
                "données d'ajustement du normaliseur. L'ajuster sur des données qui les couvrent "
                "(p. ex. target_norm_stats='target' ou 'target_unlabeled')."
            )
        out = df.copy()
        values = df[self.feature_cols].to_numpy(dtype=np.float64)
        out[self.feature_cols] = (values - self.mean_[groups]) / self.std_[groups]
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    @property
    def fitted_conditions(self) -> list[int]:
        """Conditions pour lesquelles le normaliseur a des statistiques (``[0]`` en mode global)."""
        return [] if self.counts_ is None else [int(c) for c in np.flatnonzero(self.counts_)]

    def _groups(self, df: pd.DataFrame) -> np.ndarray:
        if self.mode == "condition":
            return df["condition"].to_numpy(dtype=np.int64)
        return np.zeros(len(df), dtype=np.int64)

    def __repr__(self) -> str:
        return f"Normalizer(mode={self.mode!r}, n_variables={len(self.feature_cols)})"
