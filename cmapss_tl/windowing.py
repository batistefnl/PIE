"""Découpage des tableaux cycle par cycle en fenêtres de longueur fixe pour les modèles séquentiels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

PadMode = Literal["edge", "drop"]


@dataclass
class WindowSet:
    """Fenêtres de ``T`` cycles consécutifs, avec la RUL au dernier cycle de chaque fenêtre.

    Attributs
    ---------
    X:
        ``(N, T, F)`` float32 : lot d'abord, puis temps, puis variables. C'est le format
        d'entrée de ``nn.LSTM(batch_first=True)`` et de
        ``nn.TransformerEncoder(batch_first=True)`` ; un TCN utilise ``X.transpose(1, 2)``
        et un MLP ``X.flatten(1)``.
    y:
        ``(N,)`` float32, cible d'entraînement : RUL réelle plafonnée à ``rul_cap``.
    rul:
        ``(N,)`` float32, RUL réelle non plafonnée.
    unit:
        ``(N,)`` numéro du moteur de chaque fenêtre.
    end_cycle:
        ``(N,)`` cycle de fin de la fenêtre (celui auquel se rapporte la RUL).
    n_pad:
        ``(N,)`` nombre de pas de complétion en début de fenêtre (non nul seulement pour
        les moteurs plus courts que la fenêtre).
    """

    X: np.ndarray
    y: np.ndarray
    rul: np.ndarray
    unit: np.ndarray
    end_cycle: np.ndarray
    n_pad: np.ndarray
    domain: str = ""
    split: str = ""
    feature_names: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.y)

    def __repr__(self) -> str:
        return (
            f"WindowSet({self.domain}/{self.split} : X{tuple(self.X.shape)}, "
            f"{self.n_units} moteurs, fenêtres complétées={int((self.n_pad > 0).sum())})"
        )

    @property
    def n_units(self) -> int:
        return int(len(np.unique(self.unit)))

    @property
    def units(self) -> np.ndarray:
        return np.unique(self.unit)

    def flat(self) -> np.ndarray:
        """``X`` mis à plat en ``(N, T * F)``, temps d'abord, pour les modèles à entrée vectorielle."""
        return self.X.reshape(len(self.X), -1)

    def select_units(self, units) -> "WindowSet":
        """Fenêtres des moteurs donnés uniquement."""
        mask = np.isin(self.unit, np.asarray(units))
        return WindowSet(
            X=self.X[mask], y=self.y[mask], rul=self.rul[mask], unit=self.unit[mask],
            end_cycle=self.end_cycle[mask], n_pad=self.n_pad[mask],
            domain=self.domain, split=self.split, feature_names=list(self.feature_names),
        )


def make_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    window: int,
    *,
    stride: int = 1,
    last_only: bool = False,
    pad: PadMode = "edge",
    rul_cap: float | None = None,
    domain: str = "",
    split: str = "",
) -> WindowSet:
    """Découpe la trajectoire de chaque moteur en fenêtres de ``window`` cycles.

    Paramètres
    ----------
    df:
        Lignes d'un ou plusieurs moteurs, avec ``unit``, ``cycle``, ``RUL`` et ``feature_cols``.
    stride:
        Pas entre deux fenêtres consécutives d'un moteur. Les fenêtres sont alignées sur le
        dernier cycle : la dernière fenêtre (la plus proche de la panne) est toujours gardée.
    last_only:
        Ne garder que la fenêtre qui se termine au dernier cycle observé de chaque moteur :
        le protocole de test officiel de C-MAPSS (une prédiction par moteur de test).
    pad:
        Traitement d'un moteur plus court que ``window``. ``"edge"`` répète son premier
        cycle en début de fenêtre pour que chaque moteur soit évalué ; ``"drop"`` ignore le
        moteur. Seul le protocole « dernière fenêtre » produit des fenêtres complétées : en
        mode glissant, un moteur fournit des fenêtres finissant au cycle ``window`` et après.
    rul_cap:
        Plafond appliqué à la cible ``y`` (RUL linéaire par morceaux). ``None`` : pas de plafond.
    """
    if window < 1 or stride < 1:
        raise ValueError("window et stride doivent être strictement positifs.")
    if pad not in ("edge", "drop"):
        raise ValueError(f"Mode de complétion inconnu {pad!r}.")

    df = df.sort_values(["unit", "cycle"], kind="stable")
    units = df["unit"].to_numpy()
    values = df[feature_cols].to_numpy(dtype=np.float32)
    cycles = df["cycle"].to_numpy()
    ruls = df["RUL"].to_numpy(dtype=np.float32)
    starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
    stops = np.r_[starts[1:], len(units)]

    X_parts, idx_parts, pad_parts = [], [], []
    for start, stop in zip(starts, stops):
        length = stop - start
        seq = values[start:stop]
        if length < window:
            if pad == "drop" or not last_only:
                continue
            n_pad = window - length
            seq = np.concatenate([np.repeat(seq[:1], n_pad, axis=0), seq], axis=0)
            X_parts.append(seq[None])
            idx_parts.append(np.array([stop - 1]))
            pad_parts.append(np.array([n_pad]))
            continue
        if last_only:
            X_parts.append(seq[-window:][None])
            idx_parts.append(np.array([stop - 1]))
            pad_parts.append(np.array([0]))
            continue
        # La fenêtre k finit à la ligne (window - 1 + k) ; fins espacées de `stride` depuis la dernière ligne.
        ends = np.arange(length - 1, window - 2, -stride)[::-1]
        all_windows = sliding_window_view(seq, window, axis=0)  # (n, F, window), une vue
        X_parts.append(np.ascontiguousarray(all_windows[ends - (window - 1)].transpose(0, 2, 1)))
        idx_parts.append(start + ends)
        pad_parts.append(np.zeros(len(ends), dtype=np.int64))

    n_feat = len(feature_cols)
    if not X_parts:
        X = np.empty((0, window, n_feat), dtype=np.float32)
        idx = np.empty(0, dtype=np.int64)
        n_pad = np.empty(0, dtype=np.int64)
    else:
        X = np.concatenate(X_parts).astype(np.float32, copy=False)
        idx = np.concatenate(idx_parts)
        n_pad = np.concatenate(pad_parts)

    rul = ruls[idx]
    y = rul if rul_cap is None else np.minimum(rul, np.float32(rul_cap))
    return WindowSet(
        X=X,
        y=y.astype(np.float32),
        rul=rul.astype(np.float32),
        unit=units[idx].astype(np.int32),
        end_cycle=cycles[idx].astype(np.int32),
        n_pad=n_pad.astype(np.int16),
        domain=domain,
        split=split,
        feature_names=list(feature_cols),
    )
