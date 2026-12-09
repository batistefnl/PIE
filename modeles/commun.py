"""Socle commun des scripts de modèles du benchmark (lstm.py, mlp.py).

Tous les modèles y suivent le même protocole, celui de modeles/transformer.py, pour que
leurs écarts ne viennent que de l'architecture :

* données : `build_transfer_data` (mêmes moteurs, même normalisation, mêmes fenêtres) ;
* entraînement : cible RUL plafonnée / 125, perte MSE, AdamW, poids de la meilleure époque
  de validation, arrêt après ``--patience`` époques sans progrès ;
* hyperparamètres : réglages par défaut, ou successive halving sur la validation source
  (réglages par défaut + 8 tirages dans l'espace du modèle, 3 -> 9 -> 27 époques) ;
* évaluation : plusieurs graines, RMSE et MAE sur le test (`cmapss_tl.evaluate`) ; avec
  ``--cible``, les bras « sans adaptation », « fine-tuning » et « cible seule ».

Un script de modèle décrit son réseau, ses réglages par défaut et son espace de recherche
dans une :class:`SpecModele`, puis appelle :func:`executer`.

Sorties, dans sorties/ (non versionné), nommées ``<modele>_<scenario>`` :

* ``.csv`` : une ligne par graine et par bras, avec les colonnes de transformer.py plus
  ``n_parametres`` et ``duree_s`` ;
* ``_predictions.csv`` : la RUL prédite pour chaque moteur de test, pour comparer les
  modèles moteur par moteur ;
* ``_config.json`` : arguments, hyperparamètres, configuration de la pipeline, moteurs de
  chaque jeu, versions des bibliothèques et matériel ;
* avec ``--recherche`` : ``<modele>_<source>_recherche.csv`` et ``<modele>_<source>_params.json``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import cmapss_tl
from cmapss_tl import (
    SUBSETS, DomainData, PipelineConfig, TransferData, WindowSet, build_transfer_data, evaluate, rmse,
)
from cmapss_tl.torch_utils import make_loader, predict, seed_everything

RACINE = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass(frozen=True)
class SpecModele:
    """Ce qu'un script de modèle fournit au socle commun.

    ``nom`` est écrit dans la colonne ``modele`` des résultats ; ``prefixe`` commence le nom
    des fichiers de sortie. ``construire(n_features, window, params)`` renvoie un réseau qui
    prend des fenêtres ``(B, window, n_features)`` et renvoie ``(B,)``, la RUL divisée par le
    plafond. ``tirer_params(rng)`` tire une configuration dans l'espace de recherche, avec
    les mêmes clés que ``params_defaut``.
    """

    nom: str
    prefixe: str
    construire: Callable[[int, int, dict], nn.Module]
    params_defaut: dict
    tirer_params: Callable[[np.random.Generator], dict]

    def nouveau_modele(self, data: TransferData, params: dict, graine: int) -> nn.Module:
        torch.manual_seed(graine)
        return self.construire(data.n_features, data.window, params)


def nombre_parametres(modele: nn.Module) -> int:
    return sum(p.numel() for p in modele.parameters() if p.requires_grad)


# --------------------------------------------------------------------------------------
# Entraînement
# --------------------------------------------------------------------------------------

class Entrainement:
    """Un modèle en cours d'entraînement, que l'on peut poursuivre époque par époque.

    La cible est la RUL plafonnée divisée par ``echelle`` (le plafond, 125) ; le RMSE de
    validation est en cycles, sur la RUL plafonnée. Les poids de la meilleure époque de
    validation sont gardés. Chaque entraînement a son propre état aléatoire (ordre des
    lots, dropout) : on peut en mener plusieurs en alternance, comme dans le successive
    halving, sans qu'ils s'influencent. ``duree_s`` cumule le temps passé dans
    :meth:`epoques`, validation comprise.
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
        self.duree_s = 0.0

    def epoques(self, n: int, patience: int | None = None, verbose: bool = False) -> float:
        """Poursuit l'entraînement pendant ``n`` époques (moins en cas d'arrêt anticipé)."""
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

            rmse_val = rmse(self.val.y, predict(self.model, self.val, target_scale=self.echelle))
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


def choisir_params(spec: SpecModele, args: argparse.Namespace, data: TransferData, creer,
                   sortie: Path) -> dict:
    """Hyperparamètres de l'expérience : recherche, fichier --params, ou réglages par défaut."""
    if args.recherche:
        print(f"\nSuccessive halving sur la validation {data.source.name}")
        rng = np.random.default_rng(42)
        configs = [dict(spec.params_defaut)] + [spec.tirer_params(rng) for _ in range(8)]
        debut = time.time()
        params, historique = successive_halving(configs, lambda p: creer(p, data.source, args.graines[0]))
        print(f"  durée : {(time.time() - debut) / 60:.1f} min")
        historique.to_csv(sortie / f"{spec.prefixe}_{args.source}_recherche.csv", index=False)
        fichier = sortie / f"{spec.prefixe}_{args.source}_params.json"
        fichier.write_text(json.dumps(params, indent=1), encoding="utf-8")
        print(f"  écrit : {fichier}")
        return params
    if args.params:
        params = json.loads(Path(args.params).read_text(encoding="utf-8"))
        ecarts = sorted(set(params) ^ set(spec.params_defaut))
        if ecarts:
            sys.exit(f"{args.params} : hyperparamètres manquants ou inconnus pour le {spec.nom} : {ecarts}")
        return params
    return dict(spec.params_defaut)


# --------------------------------------------------------------------------------------
# Évaluation et sorties
# --------------------------------------------------------------------------------------

def evaluer(spec: SpecModele, data: TransferData, bras: str, domaine: DomainData, graine: int,
            params: dict, modele: nn.Module, entrainement: Entrainement) -> tuple[dict, pd.DataFrame]:
    """Une ligne de résultats (identifiants de la pipeline, réglages, coût et métriques du
    test) et la prédiction de chaque moteur de test."""
    cap = data.config.rul_cap
    test = domaine.test
    pred = predict(modele, test, target_scale=cap)
    ligne = {
        **data.run_info(),
        "modele": spec.nom,
        "bras": bras,
        "evalue_sur": domaine.name,
        "graine": graine,
        "variables": data.config.features,
        "rmse_val": rmse(domaine.val.y, predict(modele, domaine.val, target_scale=cap)),
        "epoques": entrainement.n_epoques,
        "meilleure_epoque": entrainement.meilleure_epoque,
        "n_parametres": nombre_parametres(modele),
        "duree_s": round(entrainement.duree_s, 1),
        **{f"hp_{k}": v for k, v in params.items()},
        **evaluate(test.rul, pred, cap),
    }
    predictions = pd.DataFrame({
        "modele": spec.nom,
        "scenario": data.scenario,
        "bras": bras,
        "evalue_sur": domaine.name,
        "graine": graine,
        "moteur": test.unit,
        "dernier_cycle": test.end_cycle,
        "rul_reelle": test.rul,
        "rul_predite": pred,
    })
    return ligne, predictions


def decrire_execution(spec: SpecModele, args: argparse.Namespace, data: TransferData, params: dict) -> dict:
    """Tout ce qu'il faut pour refaire l'expérience ou la décrire dans un article."""
    return {
        "modele": spec.nom,
        "date": datetime.now().isoformat(timespec="seconds"),
        "arguments": vars(args),
        "hyperparametres": params,
        "pipeline": data.config.to_dict(),
        "run_info": data.run_info(),
        "moteurs": data.split_units(),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "cmapss_tl": cmapss_tl.__version__,
        },
        "calcul": {
            "device": str(DEVICE),
            "threads": torch.get_num_threads(),
            "plateforme": platform.platform(),
        },
    }


# --------------------------------------------------------------------------------------
# Ligne de commande et expérience
# --------------------------------------------------------------------------------------

def lire_budget(texte: str) -> int | float | None:
    """'5' -> 5 moteurs, '0.1' -> 10 % du réservoir, 'tout' -> tout le réservoir."""
    if texte.lower() in ("tout", "all", "none"):
        return None
    return float(texte) if "." in texte else int(texte)


def lire_arguments(spec: SpecModele, argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=f"{spec.nom} RUL sur C-MAPSS, données de la pipeline cmapss_tl.")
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
    p.add_argument("--sortie", default=str(RACINE / "sorties"), help="dossier des résultats")
    p.add_argument("--verbose", action="store_true", help="afficher le RMSE de validation à chaque époque")
    args = p.parse_args(argv)
    if args.recherche and args.params:
        p.error("--recherche et --params sont incompatibles.")
    return args


def executer(spec: SpecModele, argv: list[str] | None = None) -> pd.DataFrame:
    """Lance l'expérience décrite par la ligne de commande (ou ``argv``), écrit ses sorties
    dans le dossier ``--sortie`` et renvoie le tableau des résultats."""
    # Sous Windows, une sortie redirigée est encodée en cp1252 par défaut : on force l'UTF-8.
    for flux in (sys.stdout, sys.stderr):
        if hasattr(flux, "reconfigure"):
            flux.reconfigure(encoding="utf-8")

    args = lire_arguments(spec, argv)
    seed_everything(args.graines[0])
    if DEVICE.type == "cpu":
        torch.set_num_threads(args.threads or max(1, (os.cpu_count() or 2) // 2))
    print(f"{spec.nom} | calcul : {DEVICE} ({torch.get_num_threads()} threads)")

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
        return Entrainement(spec.nouveau_modele(data, params, graine), params, domaine.train, domaine.val,
                            cap, graine)

    # 2. Hyperparamètres
    params = choisir_params(spec, args, data, creer, sortie)
    print(f"\nHyperparamètres : {params}")

    # 3-4. Entraînement source, puis transfert
    lignes, predictions = [], []
    src, tgt = data.source, data.target
    for graine in args.graines:
        debut = time.time()
        print(f"\nGraine {graine}")
        e = creer(params, src, graine)
        e.epoques(args.epoques, patience=args.patience, verbose=args.verbose)
        modele_source = e.meilleur_modele()
        evaluations = [evaluer(spec, data, "source", src, graine, params, modele_source, e)]

        if tgt is not None:
            evaluations.append(evaluer(spec, data, "sans adaptation", tgt, graine, params, modele_source, e))
            if tgt.train is not None:
                ft = Entrainement(copy.deepcopy(modele_source), params, tgt.train, tgt.val, cap, graine,
                                  lr=args.lr_fine_tuning)
                ft.epoques(args.epoques, patience=args.patience, verbose=args.verbose)
                evaluations.append(evaluer(spec, data, "fine-tuning", tgt, graine, params,
                                           ft.meilleur_modele(), ft))

                seule = creer(params, tgt, graine)
                seule.epoques(args.epoques, patience=args.patience, verbose=args.verbose)
                evaluations.append(evaluer(spec, data, "cible seule", tgt, graine, params,
                                           seule.meilleur_modele(), seule))

        for ligne, preds in evaluations:
            print(f"  {ligne['bras']:<16} ({ligne['evalue_sur']}) | RMSE test : {ligne['rmse_capped']:6.2f} "
                  f"(non plafonné : {ligne['rmse_raw']:6.2f}) | MAE test : {ligne['mae_capped']:6.2f}")
            lignes.append(ligne)
            predictions.append(preds)
        print(f"  durée : {time.time() - debut:.0f} s")

    resultats = pd.DataFrame(lignes)
    fichiers = {
        "résultats": sortie / f"{spec.prefixe}_{nom}.csv",
        "prédictions": sortie / f"{spec.prefixe}_{nom}_predictions.csv",
        "configuration": sortie / f"{spec.prefixe}_{nom}_config.json",
    }
    resultats.to_csv(fichiers["résultats"], index=False)
    pd.concat(predictions, ignore_index=True).to_csv(fichiers["prédictions"], index=False)
    fichiers["configuration"].write_text(
        json.dumps(decrire_execution(spec, args, data, params), indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"\nRésumé {spec.nom} sur {len(args.graines)} graine(s), RUL plafonnée à {cap:g} sauf colonnes *_raw")
    table = (resultats.groupby(["bras", "evalue_sur"], sort=False)[["rmse_capped", "mae_capped", "rmse_raw"]]
             .agg(["mean", "std"]).round(2))
    print(table.to_string())
    print(f"Paramètres entraînables : {int(resultats['n_parametres'].iloc[0]):,}")
    for quoi, fichier in fichiers.items():
        print(f"Écrit ({quoi}) : {fichier}")
    return resultats
