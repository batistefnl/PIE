"""LSTM pour prédire la RUL sur C-MAPSS, branché sur la pipeline commune (cmapss_tl).

Version script du notebook notebooks/4_deep_learning/lstm.ipynb. Seuls le réseau, ses
réglages par défaut et son espace de recherche sont propres à ce fichier : données,
entraînement, recherche d'hyperparamètres, évaluation et sorties sont ceux de
modeles/commun.py, partagés avec les autres modèles du benchmark.

Différences avec le notebook, imposées par le protocole commun :
* 24 variables (3 réglages + 21 capteurs) normalisées par condition de vol, au lieu des
  14 capteurs retenus à la main ; validation sur 20 moteurs tirés avec la graine 42, au
  lieu des moteurs 81 à 100 ;
* successive halving au lieu d'Optuna, dans le même espace de recherche ;
* 30 époques au plus et patience de 7 pour l'entraînement final (40 et 10 dans le notebook) ;
* prédictions évaluées telles quelles, sans écrêtage à [0, 125] ;
* en bidirectionnel, la tête lit l'état final de chaque sens (voir RULLSTM.forward).

Exemples, depuis la racine du dépôt :
    python modeles/lstm.py
    python modeles/lstm.py --recherche
    python modeles/lstm.py --source FD001 --cible FD002 --budget 5 --graine-fewshot 0
    python modeles/lstm.py --cible FD003 --params sorties/lstm_FD001_params.json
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

# Réglages du premier entraînement du notebook.
PARAMS_DEFAUT = {"hidden_size": 64, "n_layers": 2, "bidirectional": False, "dropout": 0.2,
                 "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 128}


class RULLSTM(nn.Module):
    """LSTM empilé : la fenêtre est lue cycle par cycle, l'état caché final passe dans une
    tête dense (Linear -> ReLU -> Dropout -> Linear) qui donne la RUL."""

    def __init__(self, n_features: int, hidden_size: int = 64, n_layers: int = 2,
                 bidirectional: bool = False, dropout: float = 0.2):
        super().__init__()
        self.n_directions = 2 if bidirectional else 1
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers=n_layers, batch_first=True,
                            dropout=dropout if n_layers > 1 else 0.0, bidirectional=bidirectional)
        self.head = nn.Sequential(nn.Linear(self.n_directions * hidden_size, 32), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        # États finaux de la dernière couche, un par sens. La sortie au dernier cycle ne
        # convient pas en bidirectionnel : le sens rétrograde n'y a lu qu'un seul cycle.
        etat = torch.cat(list(h_n[-self.n_directions:]), dim=1)
        return self.head(etat).squeeze(-1)


def construire(n_features: int, window: int, params: dict) -> RULLSTM:
    return RULLSTM(n_features, hidden_size=params["hidden_size"], n_layers=params["n_layers"],
                   bidirectional=params["bidirectional"], dropout=params["dropout"])


def tirer_params(rng: np.random.Generator) -> dict:
    """Espace de recherche de l'Optuna du notebook."""
    return {
        "hidden_size": int(rng.choice([32, 64, 128])),
        "n_layers": int(rng.integers(1, 4)),
        "bidirectional": bool(rng.integers(0, 2)),
        "dropout": float(rng.uniform(0.1, 0.4)),
        "lr": float(10 ** rng.uniform(-4, np.log10(3e-3))),
        "weight_decay": float(10 ** rng.uniform(-5, -3)),
        "batch_size": int(rng.choice([64, 128, 256])),
    }


SPEC = SpecModele(nom="LSTM", prefixe="lstm", construire=construire, params_defaut=PARAMS_DEFAUT,
                  tirer_params=tirer_params)


if __name__ == "__main__":
    executer(SPEC)
