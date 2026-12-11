"""TCN pour prédire la RUL sur C-MAPSS, branché sur la pipeline commune (cmapss_tl).

Version script du notebook notebooks/4_deep_learning/tcn.ipynb. Les données viennent de
`build_transfer_data` ; entraînement, recherche d'hyperparamètres et évaluation sont ceux
des autres scripts de modeles/ (même boucle, même successive halving, mêmes graines),
pour que les modèles ne diffèrent que par leur architecture.

Différences avec le notebook, imposées par ce protocole commun :
* 24 variables (3 réglages + 21 capteurs) normalisées par condition de vol, au lieu des
  14 capteurs retenus à la main ; validation sur 20 moteurs tirés avec la graine 42, au
  lieu des moteurs 81 à 100 ;
* successive halving au lieu d'Optuna, dans le même espace de recherche ; une configuration
  dont le champ réceptif est inférieur à la fenêtre est tirée de nouveau au lieu d'être
  élaguée ;
* premier entraînement en AdamW avec un weight_decay nul (équivalent à l'Adam du notebook) ;
* 30 époques au plus et patience de 7 pour l'entraînement final (50 et 10 dans le premier
  entraînement du notebook) ;
* prédictions évaluées telles quelles, sans écrêtage à [0, 125] ;
* RMSE et MAE de la pipeline ; le RMSE sur RUL <= 50 est calculé par benchmark.py à partir
  des prédictions, le score NASA n'est plus calculé.

Déroulé :
1. construire les données (jeu source, et jeu cible si --cible est donné) ;
2. hyperparamètres : réglages par défaut, --recherche pour un successive halving sur la
   validation source (9 configurations, 3 -> 9 -> 27 époques), ou --params ;
3. entraîner sur la source avec plusieurs graines, évaluer sur le test source ;
4. avec --cible : sans adaptation, fine-tuning et « cible seule », comme le Transformer.

Sorties, dans results/tcn/ (lues par benchmark.py) :
* <scenario>_resultats.csv : une ligne par graine et par bras ;
* <scenario>_predictions.csv : la RUL prédite pour chaque moteur de test ;
* avec --recherche : <source>_recherche.csv et <source>_params.json.

Exemples, depuis la racine du dépôt :
    python modeles/tcn.py
    python modeles/tcn.py --recherche
    python modeles/tcn.py --source FD001 --cible FD002 --budget 5 --graine-fewshot 0
    python modeles/tcn.py --cible FD003 --params results/tcn/FD001_params.json
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

# Sous Windows, une sortie redirigée est encodée en cp1252 par défaut : on force l'UTF-8.
for _flux in (sys.stdout, sys.stderr):
    if hasattr(_flux, "reconfigure"):
        _flux.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from cmapss_tl import (  # noqa: E402
    SUBSETS, DomainData, PipelineConfig, TransferData, WindowSet, build_transfer_data, evaluate, rmse,
)
from cmapss_tl.torch_utils import make_loader, predict, seed_everything  # noqa: E402

NOM = "TCN"
DOSSIER = RACINE / "results" / "tcn"

# Réglages du premier entraînement du notebook.
PARAMS_DEFAUT = {"channels": 32, "n_blocks": 4, "kernel_size": 3, "dropout": 0.1,
                 "lr": 5e-4, "weight_decay": 0.0, "batch_size": 256}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------------------
# Modèle
# --------------------------------------------------------------------------------------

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


def nouveau_modele(data: TransferData, params: dict, graine: int) -> RULTCN:
    torch.manual_seed(graine)
    return RULTCN(data.n_features, channels=params["channels"], n_blocks=params["n_blocks"],
                  kernel_size=params["kernel_size"], dropout=params["dropout"])


def tirer_params(rng: np.random.Generator, fenetre: int) -> dict:
    """Espace de recherche de l'Optuna du notebook. Les architectures dont le champ réceptif
    est inférieur à la fenêtre ne la voient pas en entier : elles sont tirées de nouveau."""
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
        if champ_receptif(params["n_blocks"], params["kernel_size"]) >= fenetre:
            return params


# --------------------------------------------------------------------------------------
# Entraînement
# --------------------------------------------------------------------------------------

class Entrainement:
    """Un modèle en cours d'entraînement, que l'on peut poursuivre époque par époque.

    La cible est la RUL plafonnée divisée par ``echelle`` (le plafond, 125) ; le RMSE de
    validation est en cycles, sur la RUL plafonnée. Les poids de la meilleure époque de
    validation sont gardés. Chaque entraînement a son propre état aléatoire (ordre des
    lots, dropout) : on peut en mener plusieurs en alternance, comme dans le successive
    halving, sans qu'ils s'influencent. Un entraînement qui diverge (prédictions non
    finies) s'arrête en gardant sa meilleure époque. ``duree_s`` cumule le temps
    d'entraînement, validation comprise.
    """

    def __init__(self, model: nn.Module, params: dict, train: WindowSet, val: WindowSet,
                 echelle: float, graine: int, lr: float | None = None):
        self.model = model.to(DEVICE)
        self.params = params
        self.val = val
        self.echelle = echelle
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=params["lr"] if lr is None else lr,
                                           weight_decay=params["weight_decay"])
        self.loader = make_loader(train, batch_size=params["batch_size"], shuffle=True, seed=graine,
                                  target_scale=echelle)
        torch.manual_seed(graine)
        self._etat_aleatoire = self._lire_etat_aleatoire()
        self.n_epoques = 0
        self.meilleure_epoque = 0
        self.meilleur_rmse = float("inf")
        self.meilleurs_poids = None
        self.sans_progres = 0
        self.diverge = False
        self.duree_s = 0.0

    def epoques(self, n: int, patience: int | None = None, verbose: bool = False) -> float:
        """Poursuit l'entraînement pendant ``n`` époques (moins en cas d'arrêt anticipé)."""
        if self.diverge:
            return self.meilleur_rmse
        debut = time.perf_counter()
        self._ecrire_etat_aleatoire(self._etat_aleatoire)
        critere = nn.MSELoss()
        for _ in range(n):
            self.model.train()
            for xb, yb in self.loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                self.optimizer.zero_grad()
                loss = critere(self.model(xb), yb)
                loss.backward()
                self.optimizer.step()
            self.n_epoques += 1

            pred_val = predict(self.model, self.val, target_scale=self.echelle)
            if not np.isfinite(pred_val).all():
                self.diverge = True
                print(f"    époque {self.n_epoques:02d} | divergence (prédictions non finies) : arrêt")
                break
            rmse_val = rmse(self.val.y, pred_val)
            if verbose:
                print(f"    époque {self.n_epoques:02d} | RMSE val : {rmse_val:.2f}")
            if rmse_val < self.meilleur_rmse:
                self.meilleur_rmse, self.meilleure_epoque = rmse_val, self.n_epoques
                self.meilleurs_poids = copy.deepcopy(self.model.state_dict())
                self.sans_progres = 0
            else:
                self.sans_progres += 1
            if patience is not None and self.sans_progres >= patience:
                break
        self._etat_aleatoire = self._lire_etat_aleatoire()
        self.duree_s += time.perf_counter() - debut
        return self.meilleur_rmse

    def meilleur_modele(self) -> nn.Module:
        if self.meilleurs_poids is None:
            raise RuntimeError("L'entraînement a divergé dès la première époque : aucun poids à garder.")
        self.model.load_state_dict(self.meilleurs_poids)
        return self.model.eval()

    @staticmethod
    def _lire_etat_aleatoire():
        return torch.get_rng_state(), (torch.cuda.get_rng_state() if DEVICE.type == "cuda" else None)

    @staticmethod
    def _ecrire_etat_aleatoire(etat) -> None:
        torch.set_rng_state(etat[0])
        if etat[1] is not None:
            torch.cuda.set_rng_state(etat[1])


# --------------------------------------------------------------------------------------
# Recherche d'hyperparamètres : successive halving
# --------------------------------------------------------------------------------------

def successive_halving(configs: list[dict], creer, n_min: int = 3, n_max: int = 27,
                       eta: int = 3) -> tuple[dict, pd.DataFrame]:
    """Choisit une configuration par successive halving (Jamieson & Talwalkar, 2016).

    Toutes les configurations sont entraînées ``n_min`` époques ; on garde le meilleur
    1/``eta`` et on poursuit leur entraînement jusqu'à ``eta`` fois plus d'époques, et
    ainsi de suite jusqu'à ``n_max`` époques ou une seule configuration. Les mauvaises
    configurations sont abandonnées tôt. ``creer(params)`` renvoie un :class:`Entrainement`.
    """
    en_course = [creer(p) for p in configs]
    budget, historique = n_min, []
    while True:
        debut = time.time()
        for e in en_course:
            e.epoques(budget - e.n_epoques)
        en_course.sort(key=lambda e: e.meilleur_rmse)
        print(f"  palier {budget:2d} époques | {len(en_course)} configuration(s) | "
              f"{time.time() - debut:4.0f} s | RMSE val : {[round(e.meilleur_rmse, 2) for e in en_course]}")
        historique += [{"epoques": budget, "rang": rang + 1, "rmse_val": e.meilleur_rmse, **e.params}
                       for rang, e in enumerate(en_course)]
        if len(en_course) == 1 or budget >= n_max:
            return en_course[0].params, pd.DataFrame(historique)
        en_course = en_course[:max(1, len(en_course) // eta)]
        budget = min(budget * eta, n_max)


# --------------------------------------------------------------------------------------
# Expérience
# --------------------------------------------------------------------------------------

def evaluer(data: TransferData, bras: str, domaine: DomainData, graine: int, params: dict,
            modele: nn.Module, entrainement: Entrainement) -> tuple[dict, pd.DataFrame]:
    """Une ligne de résultats (identifiants de la pipeline, réglages, coût et métriques du
    test) et la RUL prédite pour chaque moteur de test."""
    cap = data.config.rul_cap
    test = domaine.test
    pred = predict(modele, test, target_scale=cap)
    ligne = {
        **data.run_info(),
        "modele": NOM,
        "bras": bras,
        "evalue_sur": domaine.name,
        "graine": graine,
        "variables": data.config.features,
        "rmse_val": rmse(domaine.val.y, predict(modele, domaine.val, target_scale=cap)),
        "epoques": entrainement.n_epoques,
        "meilleure_epoque": entrainement.meilleure_epoque,
        "n_parametres": sum(p.numel() for p in modele.parameters() if p.requires_grad),
        "duree_s": round(entrainement.duree_s, 1),
        "calcul": f"{DEVICE} ({torch.get_num_threads()} threads)",
        **{f"hp_{k}": v for k, v in params.items()},
        **evaluate(test.rul, pred, cap),
    }
    predictions = pd.DataFrame({
        "modele": NOM, "scenario": data.scenario, "bras": bras, "evalue_sur": domaine.name, "graine": graine,
        "moteur": test.unit, "dernier_cycle": test.end_cycle, "rul_reelle": test.rul, "rul_predite": pred,
    })
    return ligne, predictions


def lire_budget(texte: str) -> int | float | None:
    """'5' -> 5 moteurs, '0.1' -> 10 % du réservoir, 'tout' -> tout le réservoir."""
    if texte.lower() in ("tout", "all", "none"):
        return None
    return float(texte) if "." in texte else int(texte)


def lire_arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=f"{NOM} RUL sur C-MAPSS, données de la pipeline cmapss_tl.")
    p.add_argument("--source", default="FD001", choices=SUBSETS, help="jeu d'entraînement (défaut : FD001)")
    p.add_argument("--cible", default=None, choices=SUBSETS, help="jeu de transfert (défaut : aucun)")
    p.add_argument("--budget", default="5", type=lire_budget,
                   help="moteurs cibles étiquetés : entier, fraction du réservoir, ou 'tout' (défaut : 5)")
    p.add_argument("--graine-fewshot", default=0, type=int, help="graine du tirage des moteurs cibles")
    p.add_argument("--stats-cible", default="target", choices=["target", "target_unlabeled", "source"],
                   help="données d'ajustement de la normalisation cible (voir PipelineConfig)")
    p.add_argument("--variables", default="all24", choices=["all24", "sensors21"],
                   help="all24 = 3 réglages + 21 capteurs (défaut)")
    p.add_argument("--normalisation", default="condition", choices=["condition", "global", "none"])
    p.add_argument("--fenetre", default=30, type=int, help="cycles par fenêtre (défaut : 30)")
    p.add_argument("--recherche", action="store_true", help="successive halving sur la validation source")
    p.add_argument("--params", default=None, help="fichier JSON d'hyperparamètres (écrit par --recherche)")
    p.add_argument("--graines", default=[1, 2, 3], type=int, nargs="+", help="graines d'entraînement")
    p.add_argument("--epoques", default=30, type=int, help="époques maximales (défaut : 30)")
    p.add_argument("--patience", default=7, type=int, help="arrêt après N époques sans progrès (défaut : 7)")
    p.add_argument("--lr-fine-tuning", default=1e-4, type=float, help="taux d'apprentissage du fine-tuning")
    p.add_argument("--threads", default=None, type=int,
                   help="threads CPU (défaut : un par cœur physique, le plus rapide sur CPU)")
    p.add_argument("--sortie", default=str(DOSSIER), help=f"dossier des résultats (défaut : results/{DOSSIER.name})")
    p.add_argument("--verbose", action="store_true", help="afficher le RMSE de validation à chaque époque")
    args = p.parse_args()
    if args.recherche and args.params:
        p.error("--recherche et --params sont incompatibles.")
    return args


def main() -> None:
    args = lire_arguments()
    seed_everything(args.graines[0])
    if DEVICE.type == "cpu":
        torch.set_num_threads(args.threads or max(1, (os.cpu_count() or 2) // 2))
    print(f"{NOM} | calcul : {DEVICE} ({torch.get_num_threads()} threads)")

    # 1. Données : la pipeline commune
    config = PipelineConfig(
        source=args.source, target=args.cible, features=args.variables, normalization=args.normalisation,
        target_norm_stats=args.stats_cible, window=args.fenetre,
        target_n_train=args.budget if args.cible else None, fewshot_seed=args.graine_fewshot,
    )
    data = build_transfer_data(config)
    cap = config.rul_cap
    print(data.summary().to_string(index=False))

    scenario = data.scenario.replace("->", "-")
    if args.cible:
        scenario += f"_n{data.run_info()['n_target_engines']}_s{args.graine_fewshot}"
    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)

    def creer(params: dict, domaine: DomainData, graine: int) -> Entrainement:
        return Entrainement(nouveau_modele(data, params, graine), params, domaine.train, domaine.val, cap, graine)

    # 2. Hyperparamètres
    if args.recherche:
        print(f"\nSuccessive halving sur la validation {data.source.name}")
        rng = np.random.default_rng(42)
        configs = [dict(PARAMS_DEFAUT)] + [tirer_params(rng, args.fenetre) for _ in range(8)]
        debut = time.time()
        params, historique = successive_halving(configs, lambda p: creer(p, data.source, args.graines[0]))
        print(f"  durée : {(time.time() - debut) / 60:.1f} min")
        historique.to_csv(sortie / f"{args.source}_recherche.csv", index=False)
        fichier = sortie / f"{args.source}_params.json"
        fichier.write_text(json.dumps(params, indent=1), encoding="utf-8")
        print(f"  écrit : {fichier}")
    elif args.params:
        params = json.loads(Path(args.params).read_text(encoding="utf-8"))
        ecarts = sorted(set(params) ^ set(PARAMS_DEFAUT))
        if ecarts:
            sys.exit(f"{args.params} : hyperparamètres manquants ou inconnus pour le {NOM} : {ecarts}")
    else:
        params = dict(PARAMS_DEFAUT)
    print(f"\nHyperparamètres : {params} (champ réceptif : "
          f"{champ_receptif(params['n_blocks'], params['kernel_size'])} cycles)")

    # 3-4. Entraînement source, puis transfert
    lignes, predictions = [], []
    src, tgt = data.source, data.target
    for graine in args.graines:
        debut = time.time()
        print(f"\nGraine {graine}")
        e = creer(params, src, graine)
        e.epoques(args.epoques, patience=args.patience, verbose=args.verbose)
        modele_source = e.meilleur_modele()
        evaluations = [evaluer(data, "source", src, graine, params, modele_source, e)]

        if tgt is not None:
            evaluations.append(evaluer(data, "sans adaptation", tgt, graine, params, modele_source, e))
            if tgt.train is not None:
                ft = Entrainement(copy.deepcopy(modele_source), params, tgt.train, tgt.val, cap, graine,
                                  lr=args.lr_fine_tuning)
                ft.epoques(args.epoques, patience=args.patience, verbose=args.verbose)
                evaluations.append(evaluer(data, "fine-tuning", tgt, graine, params, ft.meilleur_modele(), ft))

                seule = creer(params, tgt, graine)
                seule.epoques(args.epoques, patience=args.patience, verbose=args.verbose)
                evaluations.append(evaluer(data, "cible seule", tgt, graine, params,
                                           seule.meilleur_modele(), seule))

        for ligne, preds in evaluations:
            print(f"  {ligne['bras']:<16} ({ligne['evalue_sur']}) | RMSE test : {ligne['rmse_capped']:6.2f} "
                  f"(non plafonné : {ligne['rmse_raw']:6.2f}) | MAE test : {ligne['mae_capped']:6.2f}")
            lignes.append(ligne)
            predictions.append(preds)
        print(f"  durée : {time.time() - debut:.0f} s")

    resultats = pd.DataFrame(lignes)
    fichier_resultats = sortie / f"{scenario}_resultats.csv"
    fichier_predictions = sortie / f"{scenario}_predictions.csv"
    resultats.to_csv(fichier_resultats, index=False)
    pd.concat(predictions, ignore_index=True).to_csv(fichier_predictions, index=False)

    print(f"\nRésumé {NOM} sur {len(args.graines)} graine(s), RUL plafonnée à {cap:g} sauf colonnes *_raw")
    table = (resultats.groupby(["bras", "evalue_sur"], sort=False)[["rmse_capped", "mae_capped", "rmse_raw"]]
             .agg(["mean", "std"]).round(2))
    print(table.to_string())
    print(f"Paramètres entraînables : {int(resultats['n_parametres'].iloc[0]):,}")
    print(f"\nÉcrit : {fichier_resultats}\n        {fichier_predictions}")


if __name__ == "__main__":
    main()
