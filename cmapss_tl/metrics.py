"""Métriques d'évaluation de la prédiction de RUL."""

from __future__ import annotations

import numpy as np


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = _as_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true, y_pred = _as_arrays(y_true, y_pred)
    return float(np.mean(np.abs(y_pred - y_true)))


def nasa_score(y_true, y_pred, a_early: float = 13.0, a_late: float = 10.0) -> float:
    """Fonction de score asymétrique du challenge PHM08 (Saxena et al., 2008).

    Avec ``d = y_pred - y_true``, chaque moteur ajoute ``exp(-d / 13) - 1`` si la
    prédiction est en avance (``d < 0``) et ``exp(d / 10) - 1`` si elle est en retard :
    une prédiction tardive (qui laisserait voler un moteur au-delà de la panne) coûte plus
    cher. Plus bas = meilleur ; 0 = parfait.

    Le score est une somme sur les moteurs : il augmente avec le nombre de moteurs de test
    (100 dans FD001, 259 dans FD002). Pour comparer des jeux, utiliser ``nasa_*_mean`` de
    :func:`evaluate`.
    """
    y_true, y_pred = _as_arrays(y_true, y_pred)
    d = y_pred - y_true
    return float(np.sum(np.where(d < 0, np.exp(-d / a_early) - 1.0, np.exp(d / a_late) - 1.0)))


def evaluate(rul_true, y_pred, rul_cap: float | None = 125.0) -> dict[str, float]:
    """Toutes les métriques du benchmark pour un jeu de prédictions (en cycles).

    Les erreurs sont calculées par rapport à deux références :

    * ``*_capped`` : RUL réelle plafonnée à ``rul_cap``, comme dans la plupart des
      publications sur C-MAPSS. À utiliser pour se comparer aux résultats publiés.
    * ``*_raw`` : RUL réelle non plafonnée. Un modèle entraîné sur des cibles plafonnées
      ne peut pas prédire au-delà du plafond : ces valeurs sont plus élevées dès que des
      moteurs de test ont une RUL > ``rul_cap``.

    Les prédictions sont utilisées telles quelles (pas d'écrêtage).
    """
    rul_true, y_pred = _as_arrays(rul_true, y_pred)
    out: dict[str, float] = {"n": float(len(rul_true))}
    refs = {"raw": rul_true}
    if rul_cap is not None:
        refs = {"capped": np.minimum(rul_true, rul_cap), "raw": rul_true}
    for name, ref in refs.items():
        nasa = nasa_score(ref, y_pred)
        out[f"rmse_{name}"] = rmse(ref, y_pred)
        out[f"mae_{name}"] = mae(ref, y_pred)
        out[f"nasa_{name}"] = nasa
        out[f"nasa_{name}_mean"] = nasa / len(ref)
    return out


def _as_arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Tailles incompatibles : {y_true.shape} valeurs réelles, {y_pred.shape} prédictions."
        )
    if len(y_true) == 0:
        raise ValueError("Aucune valeur à évaluer.")
    if not np.isfinite(y_pred).all():
        raise ValueError("Les prédictions contiennent des NaN ou des infinis.")
    return y_true, y_pred
