"""TCN pour prédire la RUL sur C-MAPSS, branché sur la pipeline commune (cmapss_tl).

Différences avec le notebook, imposées par le protocole commun :
* 24 variables (3 réglages + 21 capteurs) normalisées par condition de vol, au lieu des
  14 capteurs retenus à la main ; validation sur 20 moteurs tirés avec la graine 42, au
  lieu des moteurs 81 à 100 ;
* successive halving au lieu d'Optuna, dans le même espace de recherche ; une configuration
  dont le champ réceptif est inférieur à la fenêtre (30 cycles) est retirée de nouveau au
  lieu d'être élaguée ;
* premier entraînement en AdamW avec un weight_decay nul (équivalent à l'Adam du notebook) ;
* 30 époques au plus et patience de 7 pour l'entraînement final (50 et 10 dans le premier
  entraînement du notebook) ;
* prédictions évaluées telles quelles, sans écrêtage à [0, 125] ;
* métriques du socle commun (RMSE et MAE) : le score NASA et le RMSE sur RUL <= 50 du
  notebook ne sont pas calculés.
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
PARAMS_DEFAUT = {"channels": 32, "n_blocks": 4, "kernel_size": 3, "dropout": 0.1,
                 "lr": 5e-4, "weight_decay": 0.0, "batch_size": 256}

# Fenêtre par défaut du socle commun (--fenetre) : un TCN dont le champ réceptif est plus
# court ne voit pas toute la fenêtre.
FENETRE_MIN = 30


def champ_receptif(n_blocks: int, kernel_size: int) -> int:
    """Nombre de cycles vus par la sortie du dernier cycle (deux convolutions par bloc,
    dilatation 1, 2, 4, ...)."""
    return 1 + 2 * (kernel_size - 1) * (2 ** n_blocks - 1)


class Chomp1d(nn.Module):
    """Retire le remplissage ajouté à droite, pour que la convolution reste causale."""

    def __init__(self, chomp: int):
        super().__init__()
        self.chomp = chomp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, :-self.chomp]


class TemporalBlock(nn.Module):
    """Deux convolutions causales dilatées et une connexion résiduelle (convolution 1x1
    quand le nombre de canaux change)."""

    def __init__(self, c_in: int, c_out: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size, padding=pad, dilation=dilation), Chomp1d(pad),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(c_out, c_out, kernel_size, padding=pad, dilation=dilation), Chomp1d(pad),
            nn.ReLU(), nn.Dropout(dropout),
        )
        self.downsample = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.net(x) + self.downsample(x))


class RULTCN(nn.Module):
    """TCN : blocs causaux dilatés (dilatation 1, 2, 4, ...), puis une couche linéaire sur
    la sortie du dernier cycle de la fenêtre, qui donne la RUL."""

    def __init__(self, n_features: int, channels: int = 32, n_blocks: int = 4,
                 kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        couches, c_in = [], n_features
        for i in range(n_blocks):
            couches.append(TemporalBlock(c_in, channels, kernel_size, dilation=2 ** i, dropout=dropout))
            c_in = channels
        self.tcn = nn.Sequential(*couches)
        self.head = nn.Linear(channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)                       # Conv1d attend (lot, variables, cycles)
        h = self.tcn(x)                             # (lot, canaux, cycles)
        return self.head(h[:, :, -1]).squeeze(-1)   # sortie au dernier cycle


def construire(n_features: int, window: int, params: dict) -> RULTCN:
    return RULTCN(n_features, channels=params["channels"], n_blocks=params["n_blocks"],
                  kernel_size=params["kernel_size"], dropout=params["dropout"])


def tirer_params(rng: np.random.Generator) -> dict:
    """Espace de recherche de l'Optuna du notebook. Les architectures dont le champ réceptif
    est inférieur à la fenêtre sont tirées de nouveau."""
    while True:
        params = {
            "channels": int(rng.choice([16, 32, 64])),
            "n_blocks": int(rng.integers(3, 6)),
            "kernel_size": int(rng.choice([2, 3, 5])),
            "dropout": float(rng.uniform(0.1, 0.4)),
            "lr": float(10 ** rng.uniform(-4, np.log10(2e-3))),
            "weight_decay": float(10 ** rng.uniform(-5, -3)),
            "batch_size": int(rng.choice([64, 128, 256])),
        }
        if champ_receptif(params["n_blocks"], params["kernel_size"]) >= FENETRE_MIN:
            return params


SPEC = SpecModele(nom="TCN", prefixe="tcn", construire=construire, params_defaut=PARAMS_DEFAUT,
                  tirer_params=tirer_params)


if __name__ == "__main__":
    executer(SPEC)
