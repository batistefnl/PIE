"""MLP pour prédire la RUL sur C-MAPSS, branché sur la pipeline commune (cmapss_tl).

Version script de notebooks/4_deep_learning/mlp.ipynb et main_MLP.py. Seuls le réseau, ses
réglages par défaut et son espace de recherche sont propres à ce fichier : données,
entraînement, recherche d'hyperparamètres, évaluation et sorties sont ceux de
modeles/commun.py, partagés avec les autres modèles du benchmark.

Le MLP reçoit la fenêtre mise à plat (30 cycles x 24 variables = 720 valeurs, comme dans
mlp.ipynb) : il ignore l'ordre des cycles, c'est la référence sans structure temporelle
du benchmark.

Différences avec les notebooks, imposées par le protocole commun :
* 24 variables normalisées par condition de vol ; cible = RUL plafonnée à 125 puis divisée
  par 125 (mlp.ipynb entraînait sur la RUL brute) ;
* AdamW (weight decay découplé) au lieu d'Adam avec pénalité L2 ;
* 30 époques au plus et patience de 7 (200 et 10 dans main_MLP.py) ;
* un dropout réglable, nul par défaut comme dans les notebooks ;
* successive halving pour les hyperparamètres, que les notebooks ne cherchaient pas.

Exemples, depuis la racine du dépôt :
    python modeles/mlp.py
    python modeles/mlp.py --recherche
    python modeles/mlp.py --source FD001 --cible FD002 --budget 5 --graine-fewshot 0
    python modeles/mlp.py --cible FD003 --params sorties/mlp_FD001_params.json
"""

from __future__ import annotations

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from modeles.commun import SpecModele, executer  # noqa: E402

# Réglages de main_MLP.py : deux couches cachées de 128 neurones, lots de 128.
PARAMS_DEFAUT = {"hidden_size": 128, "n_layers": 2, "dropout": 0.0,
                 "lr": 1e-4, "weight_decay": 1e-3, "batch_size": 128}


class RULMLP(nn.Module):
    """Perceptron multicouche : la fenêtre (cycles x variables) est mise à plat, puis
    ``n_layers`` couches denses de ``hidden_size`` neurones (ReLU, dropout) donnent la RUL."""

    def __init__(self, n_features: int, window: int = 30, hidden_size: int = 128, n_layers: int = 2,
                 dropout: float = 0.0):
        super().__init__()
        couches, entree = [], n_features * window
        for _ in range(n_layers):
            couches += [nn.Linear(entree, hidden_size), nn.ReLU(), nn.Dropout(dropout)]
            entree = hidden_size
        couches.append(nn.Linear(entree, 1))
        self.network = nn.Sequential(*couches)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x.flatten(1)).squeeze(-1)


def construire(n_features: int, window: int, params: dict) -> RULMLP:
    return RULMLP(n_features, window, hidden_size=params["hidden_size"], n_layers=params["n_layers"],
                  dropout=params["dropout"])


def tirer_params(rng: np.random.Generator) -> dict:
    """Largeurs des notebooks (128 à 512) et 64 ; plages de taux d'apprentissage, de weight
    decay et de lots du LSTM ; dropout de 0 à 0,4."""
    return {
        "hidden_size": int(rng.choice([64, 128, 256, 512])),
        "n_layers": int(rng.integers(1, 4)),
        "dropout": float(rng.uniform(0.0, 0.4)),
        "lr": float(10 ** rng.uniform(-4, np.log10(3e-3))),
        "weight_decay": float(10 ** rng.uniform(-5, -3)),
        "batch_size": int(rng.choice([64, 128, 256])),
    }


SPEC = SpecModele(nom="MLP", prefixe="mlp", construire=construire, params_defaut=PARAMS_DEFAUT,
                  tirer_params=tirer_params)


if __name__ == "__main__":
    executer(SPEC)
