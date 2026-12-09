"""Transformer pour prédire la RUL sur C-MAPSS, branché sur la pipeline commune (cmapss_tl).

Version script du notebook notebooks/4_deep_learning/transformer.ipynb. Les données
viennent de `build_transfer_data` : mêmes moteurs, même normalisation (z-score par
condition de vol) et mêmes fenêtres que les autres modèles du benchmark, donc des
résultats comparables entre modèles.

Déroulé :
1. construire les données (jeu source, et jeu cible si --cible est donné) ;
2. hyperparamètres : réglages par défaut, --recherche pour un successive halving sur la
   validation source (9 configurations, 3 -> 9 -> 27 époques, adapté à un CPU), ou
   --params pour reprendre ceux d'une recherche précédente ;
3. entraîner sur la source avec plusieurs graines, évaluer sur le test source ;
4. avec --cible : évaluer chaque modèle source sur le test cible sans adaptation, puis
   après fine-tuning sur les moteurs cibles du budget, et entraîner un modèle sur ces
   seuls moteurs (« cible seule ») : la référence que le transfert doit battre.

Suivi en direct (tqdm) : une barre globale (lots d'entraînement restants, temps restant
majoré), une barre par entraînement (époque, RMSE de validation, meilleur RMSE, patience)
et une barre par époque (lots, RMSE d'entraînement). Une ligne de bilan s'affiche après
chaque entraînement. Les barres vont sur stderr : `> log.txt` garde un journal propre.

Les résultats (une ligne par graine et par bras, avec data.run_info() de la pipeline)
sont écrits dans sorties/ (non versionné).

Exemples, depuis la racine du dépôt :
    python modeles/transformer.py
    python modeles/transformer.py --recherche
    python modeles/transformer.py --source FD001 --cible FD002 --budget 5 --graine-fewshot 0
    python modeles/transformer.py --cible FD003 --params sorties/transformer_FD001_params.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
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
from tqdm import tqdm  # noqa: E402

from cmapss_tl import (  # noqa: E402
    SUBSETS, DomainData, PipelineConfig, TransferData, WindowSet, build_transfer_data, evaluate, rmse,
)
from cmapss_tl.torch_utils import make_loader, predict, seed_everything  # noqa: E402

# Réglages du premier entraînement du notebook (AdamW sans weight decay = Adam).
PARAMS_DEFAUT = {"d_model": 64, "n_layers": 2, "n_heads": 4, "dropout": 0.1,
                 "lr": 5e-4, "weight_decay": 0.0, "batch_size": 256}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------------------
# Modèle
# --------------------------------------------------------------------------------------

class RULTransformer(nn.Module):
    """Encodeur Transformer : variables de chaque cycle projetées en d_model valeurs,
    position du cycle apprise, attention entre cycles, moyenne sur la fenêtre, RUL."""

    def __init__(self, n_features: int, window: int = 30, d_model: int = 64, n_heads: int = 4,
                 n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, window, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=2 * d_model,
                                           dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x) + self.pos_embedding
        x = self.encoder(x)
        return self.head(x.mean(dim=1)).squeeze(-1)


def nouveau_modele(data: TransferData, params: dict, graine: int) -> RULTransformer:
    torch.manual_seed(graine)
    return RULTransformer(data.n_features, data.window, d_model=params["d_model"], n_heads=params["n_heads"],
                          n_layers=params["n_layers"], dropout=params["dropout"])


# --------------------------------------------------------------------------------------
# Entraînement
# --------------------------------------------------------------------------------------

class Entrainement:
    """Un modèle en cours d'entraînement, que l'on peut poursuivre époque par époque.

    La cible est la RUL plafonnée divisée par ``echelle`` (le plafond, 125) ; le RMSE de
    validation est en cycles, sur la RUL plafonnée. Les poids de la meilleure époque de
    validation sont gardés. Chaque entraînement a son propre état aléatoire (ordre des
    lots, dropout) : on peut en mener plusieurs en alternance, comme dans le successive
    halving, sans qu'ils s'influencent.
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
        self.arret_anticipe = False

    def epoques(self, n: int, patience: int | None = None, verbose: bool = False,
                nom: str | None = None, totale: tqdm | None = None) -> float:
        """Poursuit l'entraînement pendant ``n`` époques (moins en cas d'arrêt anticipé).

        Suivi en direct : une barre des époques (``nom`` en libellé ; RMSE de validation,
        meilleur RMSE, patience) et une barre des lots de l'époque en cours (RMSE
        d'entraînement en cycles, moyenne glissante sur l'époque, dropout actif). ``totale``
        est une barre de progression globale, en lots, avancée à chaque lot ; en cas d'arrêt
        anticipé, les lots des époques non faites y sont comptés d'un coup.
        """
        self._ecrire_etat_aleatoire(self._etat_aleatoire)
        critere = nn.MSELoss()
        arret_anticipe = False
        barre = tqdm(total=n, desc=nom or "entraînement", unit="époque", position=1, leave=False,
                     dynamic_ncols=True)
        for i in range(n):
            self.model.train()
            lots = tqdm(self.loader, desc=f"époque {self.n_epoques + 1}", unit="lot", position=2, leave=False,
                        dynamic_ncols=True)
            somme, nb = 0.0, 0
            for xb, yb in lots:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                self.optimizer.zero_grad()
                loss = critere(self.model(xb), yb)
                loss.backward()
                self.optimizer.step()
                somme, nb = somme + loss.item() * len(yb), nb + len(yb)
                lots.set_postfix_str(f"RMSE train {math.sqrt(somme / nb) * self.echelle:.2f}", refresh=False)
                if totale is not None:
                    totale.update(1)
            lots.close()
            self.n_epoques += 1

            rmse_val = rmse(self.val.y, predict(self.model, self.val, target_scale=self.echelle))
            if verbose:
                tqdm.write(f"    époque {self.n_epoques:02d} | RMSE train : {math.sqrt(somme / nb) * self.echelle:.2f}"
                           f" | RMSE val : {rmse_val:.2f}")
            if rmse_val < self.meilleur_rmse:
                self.meilleur_rmse, self.meilleure_epoque = rmse_val, self.n_epoques
                self.meilleurs_poids = copy.deepcopy(self.model.state_dict())
                self.sans_progres = 0
            else:
                self.sans_progres += 1
            suivi = (f"val {rmse_val:.2f} | meilleur {self.meilleur_rmse:.2f} (ép. {self.meilleure_epoque})")
            if patience is not None:
                suivi += f" | sans progrès {self.sans_progres}/{patience}"
            barre.set_postfix_str(suivi, refresh=False)
            barre.update(1)
            if patience is not None and self.sans_progres >= patience:
                arret_anticipe = True
                if totale is not None:
                    totale.update((n - i - 1) * len(self.loader))
                break
        barre.close()
        self.arret_anticipe = arret_anticipe
        self._etat_aleatoire = self._lire_etat_aleatoire()
        return self.meilleur_rmse

    def bilan(self, libelle: str, duree: float) -> str:
        """Une ligne de bilan après un entraînement, pour le journal."""
        arret = ", arrêt anticipé" if self.arret_anticipe else ""
        return (f"  {libelle:<12} | {self.n_epoques} époques (meilleure : {self.meilleure_epoque}{arret}) "
                f"| RMSE val : {self.meilleur_rmse:.2f} | {duree:.0f} s")

    def meilleur_modele(self) -> nn.Module:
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

def tirer_params(rng: np.random.Generator) -> dict:
    """Espace de recherche de l'ancien Optuna, sans d_model=128 (3 fois plus lent par époque
    sur CPU) ni batch_size=64 (beaucoup de petits lots, mal adaptés au CPU)."""
    return {
        "d_model": int(rng.choice([32, 64])),
        "n_layers": int(rng.integers(1, 4)),
        "n_heads": int(rng.choice([2, 4])),
        "dropout": float(rng.uniform(0.1, 0.4)),
        "lr": float(10 ** rng.uniform(-4, -3)),
        "weight_decay": float(10 ** rng.uniform(-5, -3)),
        "batch_size": int(rng.choice([128, 256, 512])),
    }


def successive_halving(configs: list[dict], creer, n_min: int = 3, n_max: int = 27,
                       eta: int = 3) -> tuple[dict, pd.DataFrame]:
    """Choisit une configuration par successive halving (Jamieson & Talwalkar, 2016).

    Toutes les configurations sont entraînées ``n_min`` époques ; on garde le meilleur
    1/``eta`` et on poursuit leur entraînement jusqu'à ``eta`` fois plus d'époques, et
    ainsi de suite jusqu'à ``n_max`` époques ou une seule configuration. Les mauvaises
    configurations sont abandonnées tôt. ``creer(params)`` renvoie un :class:`Entrainement`.
    """
    # Nombre total d'époques du calendrier, connu d'avance (pas d'arrêt anticipé ici).
    total, n, b, fait = 0, len(configs), n_min, 0
    while True:
        total += n * (b - fait)
        if n == 1 or b >= n_max:
            break
        n, fait, b = max(1, n // eta), b, min(b * eta, n_max)

    numeros = {id(p): i + 1 for i, p in enumerate(configs)}
    en_course = [creer(p) for p in configs]
    budget, historique = n_min, []
    barre = tqdm(total=total, desc="Recherche", unit="époque", position=0, dynamic_ncols=True)
    while True:
        debut = time.time()
        for rang, e in enumerate(en_course):
            nom = f"palier {budget} ép. · config {numeros[id(e.params)]} ({rang + 1}/{len(en_course)})"
            a_faire = budget - e.n_epoques
            e.epoques(a_faire, nom=nom)
            barre.update(a_faire)
        en_course.sort(key=lambda e: e.meilleur_rmse)
        tqdm.write(f"  palier {budget:2d} époques | {len(en_course)} configuration(s) | "
                   f"{time.time() - debut:4.0f} s | RMSE val : {[round(e.meilleur_rmse, 2) for e in en_course]}")
        historique += [{"epoques": budget, "rang": rang + 1, "rmse_val": e.meilleur_rmse, **e.params}
                       for rang, e in enumerate(en_course)]
        if len(en_course) == 1 or budget >= n_max:
            barre.close()
            return en_course[0].params, pd.DataFrame(historique)
        en_course = en_course[:max(1, len(en_course) // eta)]
        budget = min(budget * eta, n_max)


# --------------------------------------------------------------------------------------
# Expérience
# --------------------------------------------------------------------------------------

def resultat(data: TransferData, bras: str, domaine: DomainData, graine: int, params: dict,
             modele: nn.Module, entrainement: Entrainement | None) -> dict:
    """Une ligne de résultats : identifiants de la pipeline, réglages et métriques du test."""
    cap = data.config.rul_cap
    test = domaine.test
    ligne = {
        **data.run_info(),
        "modele": "Transformer",
        "bras": bras,
        "evalue_sur": domaine.name,
        "graine": graine,
        "variables": data.config.features,
        "rmse_val": rmse(domaine.val.y, predict(modele, domaine.val, target_scale=cap)),
        "epoques": entrainement.n_epoques if entrainement else 0,
        "meilleure_epoque": entrainement.meilleure_epoque if entrainement else 0,
        **{f"hp_{k}": v for k, v in params.items()},
    }
    return {**ligne, **evaluate(test.rul, predict(modele, test, target_scale=cap), cap)}


def lire_budget(texte: str) -> int | float | None:
    """'5' -> 5 moteurs, '0.1' -> 10 % du réservoir, 'tout' -> tout le réservoir."""
    if texte.lower() in ("tout", "all", "none"):
        return None
    return float(texte) if "." in texte else int(texte)


def lire_arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Transformer RUL sur C-MAPSS, données de la pipeline cmapss_tl.")
    p.add_argument("--source", default="FD001", choices=SUBSETS, help="jeu d'entraînement (défaut : FD001)")
    p.add_argument("--cible", default=None, choices=SUBSETS, help="jeu de transfert (défaut : aucun)")
    p.add_argument("--budget", default="5", type=lire_budget,
                   help="moteurs cibles étiquetés : entier, fraction du réservoir, ou 'tout' (défaut : 5)")
    p.add_argument("--graine-fewshot", default=0, type=int, help="graine du tirage des moteurs cibles")
    p.add_argument("--stats-cible", default="target", choices=["target", "target_unlabeled", "source"],
                   help="données d'ajustement de la normalisation cible (voir PipelineConfig)")
    p.add_argument("--variables", default="all24", choices=["all24", "sensors21"],
                   help="all24 = 3 réglages + 21 capteurs, comme le notebook (défaut)")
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
    p.add_argument("--sortie", default=str(RACINE / "sorties"), help="dossier des résultats")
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
    print(f"Calcul : {DEVICE} ({torch.get_num_threads()} threads)")

    # 1. Données : la pipeline commune
    config = PipelineConfig(
        source=args.source, target=args.cible, features=args.variables, normalization=args.normalisation,
        target_norm_stats=args.stats_cible, window=args.fenetre,
        target_n_train=args.budget if args.cible else None, fewshot_seed=args.graine_fewshot,
    )
    data = build_transfer_data(config)
    cap = config.rul_cap
    print(data.summary().to_string(index=False))

    nom = data.scenario.replace("->", "-")
    if args.cible:
        nom += f"_n{data.run_info()['n_target_engines']}_s{args.graine_fewshot}"
    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)

    def creer(params: dict, domaine: DomainData, graine: int) -> Entrainement:
        return Entrainement(nouveau_modele(data, params, graine), params, domaine.train, domaine.val, cap, graine)

    # 2. Hyperparamètres
    if args.recherche:
        print(f"\nSuccessive halving sur la validation {data.source.name}")
        rng = np.random.default_rng(42)
        configs = [PARAMS_DEFAUT] + [tirer_params(rng) for _ in range(8)]
        debut = time.time()
        params, historique = successive_halving(configs, lambda p: creer(p, data.source, args.graines[0]))
        print(f"  durée : {(time.time() - debut) / 60:.1f} min")
        historique.to_csv(sortie / f"transformer_{args.source}_recherche.csv", index=False)
        fichier = sortie / f"transformer_{args.source}_params.json"
        fichier.write_text(json.dumps(params, indent=1), encoding="utf-8")
        print(f"  écrit : {fichier}")
    elif args.params:
        params = json.loads(Path(args.params).read_text(encoding="utf-8"))
    else:
        params = dict(PARAMS_DEFAUT)
    print(f"\nHyperparamètres : {params}")

    # 3-4. Entraînement source, puis transfert
    lignes = []
    src, tgt = data.source, data.target
    avec_cible = tgt is not None and tgt.train is not None

    # Barre globale en lots d'entraînement (le coût réel), au maximum d'époques : un arrêt
    # anticipé y compte d'un coup les lots restants, donc le temps restant est un majorant.
    def n_lots(ws: WindowSet) -> int:
        return math.ceil(len(ws.y) / params["batch_size"])
    lots_graine = n_lots(src.train) + (2 * n_lots(tgt.train) if avec_cible else 0)
    totale = tqdm(total=len(args.graines) * args.epoques * lots_graine, desc="Total", unit="lot",
                  position=0, dynamic_ncols=True)

    for k, graine in enumerate(args.graines, start=1):
        debut = time.time()
        tqdm.write(f"\nGraine {graine} ({k}/{len(args.graines)})")
        totale.set_postfix_str(f"graine {graine} ({k}/{len(args.graines)})")

        def entrainer(e: Entrainement, bras: str) -> Entrainement:
            t0 = time.time()
            e.epoques(args.epoques, patience=args.patience, verbose=args.verbose,
                      nom=f"graine {graine} · {bras}", totale=totale)
            tqdm.write(e.bilan(bras, time.time() - t0))
            return e

        e = entrainer(creer(params, src, graine), "source")
        modele_source = e.meilleur_modele()
        lignes_graine = [resultat(data, "source", src, graine, params, modele_source, e)]

        if tgt is not None:
            lignes_graine.append(resultat(data, "sans adaptation", tgt, graine, params, modele_source, e))
            if avec_cible:
                ft = entrainer(Entrainement(copy.deepcopy(modele_source), params, tgt.train, tgt.val, cap, graine,
                                            lr=args.lr_fine_tuning), "fine-tuning")
                lignes_graine.append(resultat(data, "fine-tuning", tgt, graine, params, ft.meilleur_modele(), ft))

                seule = entrainer(creer(params, tgt, graine), "cible seule")
                lignes_graine.append(resultat(data, "cible seule", tgt, graine, params,
                                              seule.meilleur_modele(), seule))

        for ligne in lignes_graine:
            tqdm.write(f"  {ligne['bras']:<16} ({ligne['evalue_sur']}) | RMSE test : {ligne['rmse_capped']:6.2f} "
                       f"(non plafonné : {ligne['rmse_raw']:6.2f}) | MAE test : {ligne['mae_capped']:6.2f}")
        tqdm.write(f"  durée : {time.time() - debut:.0f} s")
        lignes += lignes_graine
    totale.close()

    resultats = pd.DataFrame(lignes)
    fichier = sortie / f"transformer_{nom}.csv"
    resultats.to_csv(fichier, index=False)

    print(f"\nRésumé sur {len(args.graines)} graine(s), RUL plafonnée à {cap:g} sauf colonnes *_raw")
    table = (resultats.groupby(["bras", "evalue_sur"], sort=False)[["rmse_capped", "mae_capped", "rmse_raw"]]
             .agg(["mean", "std"]).round(2))
    print(table.to_string())
    print(f"\nÉcrit : {fichier}")


if __name__ == "__main__":
    main()
