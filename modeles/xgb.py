"""XGBoost pour prédire la RUL sur C-MAPSS, branché sur la pipeline commune (cmapss_tl).

Chaque fenêtre (30 cycles x 24 variables) est mise à plat en 720 valeurs, comme pour le
MLP. La cible est la RUL plafonnée à 125 ; l'arrêt anticipé choisit le nombre d'arbres
sur le RMSE de validation.

Déroulé :
1. construire les données (jeu source, et jeu cible si --cible est donné) ;
2. hyperparamètres : réglages par défaut, --recherche pour un successive halving sur la
   validation source (27 candidats, 100 -> 300 -> 1500 arbres), ou --params ;
3. entraîner sur la source avec plusieurs graines, évaluer sur le test source ;
4. avec --cible : modèle source sans adaptation, modèle « cible seule », fine-tuning
   (arbres ajoutés au modèle source), correction résiduelle et réentraînement
   source + cible pondéré.

Sorties, dans results/xgb/ (lues par benchmark.py) :
* <scenario>_resultats.csv : une ligne par graine et par bras, mêmes colonnes que les
  réseaux de modeles/, avec le nombre d'arbres au lieu du nombre de paramètres ;
* <scenario>_predictions.csv : la RUL prédite pour chaque moteur de test ;
* <scenario>_source.json : le modèle source de la première graine ;
* avec --recherche : <source>_params.json.

Exemples, depuis la racine du dépôt :
    python modeles/xgb.py
    python modeles/xgb.py --recherche
    python modeles/xgb.py --source FD001 --cible FD002 --budget 5 --graine-fewshot 0
    python modeles/xgb.py --cible FD003 --params results/xgb/FD001_params.json
"""

from __future__ import annotations

import argparse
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
from xgboost import XGBRegressor  # noqa: E402

from cmapss_tl import SUBSETS, DomainData, PipelineConfig, TransferData, build_transfer_data, evaluate, rmse  # noqa: E402

NOM = "XGBoost"
DOSSIER = RACINE / "results" / "xgb"

PARAMS_DEFAUT = {"max_depth": 6, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8,
                 "min_child_weight": 3, "reg_lambda": 1.0, "reg_alpha": 0.0, "gamma": 0.0}

MAX_ARBRES = 1500          # plafond du nombre d'arbres (l'arrêt anticipé choisit le nombre réel)
PATIENCE = 50              # arrêt anticipé sur le RMSE de validation (30 pour la baseline du notebook)
GRAINES_MODELE = (1, 2, 3)  # graines d'entraînement (subsample et colsample sont aléatoires)
POIDS_CIBLE = 10.0         # surpondération de la cible dans « source + cible pondéré »

PETIT = {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8,
         "colsample_bytree": 0.8, "min_child_weight": 3}
AFFINAGE = {"n_estimators": 150, "learning_rate": 0.03, "max_depth": 4, "subsample": 0.8,
            "colsample_bytree": 0.8, "min_child_weight": 3}
RESIDUEL = {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8,
            "colsample_bytree": 0.8, "min_child_weight": 3}


def aplatir(fenetres) -> np.ndarray:
    """(N, fenêtre, variables) -> (N, fenêtre * variables)."""
    X = np.asarray(fenetres.X, dtype=np.float32)
    return X.reshape(len(X), -1)


def creer(params: dict, graine: int, patience: int | None = PATIENCE, **extra) -> XGBRegressor:
    """XGBRegressor avec les réglages communs. `params` peut fixer n_estimators."""
    reglages = {"n_estimators": MAX_ARBRES, **params, **extra}
    return XGBRegressor(early_stopping_rounds=patience, eval_metric="rmse", random_state=graine,
                        n_jobs=-1, tree_method="hist", **reglages)


def entrainer(params: dict, train, val, graine: int, patience: int | None = PATIENCE) -> tuple[XGBRegressor, float]:
    """Entraîne sur `train`, arrêt anticipé sur le RMSE de `val` (cibles plafonnées à 125).
    Renvoie le modèle et la durée de l'entraînement en secondes."""
    debut = time.perf_counter()
    modele = creer(params, graine, patience)
    modele.fit(aplatir(train), train.y, eval_set=[(aplatir(val), val.y)], verbose=False)
    return modele, time.perf_counter() - debut


def rmse_validation(modele: XGBRegressor) -> float:
    return float(modele.best_score)


def tirer_params(rng: np.random.Generator) -> dict:
    """Espace de recherche de l'Optuna du notebook."""
    return {
        "max_depth": int(rng.integers(3, 10)),
        "learning_rate": float(10 ** rng.uniform(np.log10(0.02), np.log10(0.2))),
        "subsample": float(rng.uniform(0.5, 1.0)),
        "colsample_bytree": float(rng.uniform(0.2, 1.0)),
        "min_child_weight": int(rng.integers(1, 21)),
        "reg_lambda": float(10 ** rng.uniform(-2, 1)),
        "reg_alpha": float(10 ** rng.uniform(-3, 0)),
        "gamma": float(rng.uniform(0.0, 5.0)),
    }


def recherche(data, n_candidats: int = 27, paliers: tuple[int, ...] = (100, 300, MAX_ARBRES),
              reduction: int = 3, graine: int = 42) -> dict:
    """Chaque palier entraîne les candidats restants avec un nombre d'arbres plus grand et ne
    garde que le meilleur tiers (RMSE de validation). La cible et le test ne servent jamais."""
    rng = np.random.default_rng(graine)
    candidats = [tirer_params(rng) for _ in range(n_candidats)]
    train, val = data.source.train, data.source.val
    for palier in paliers:
        scores = []
        for params in candidats:
            modele = creer({**params, "n_estimators": palier}, graine=42, patience=30)
            modele.fit(aplatir(train), train.y, eval_set=[(aplatir(val), val.y)], verbose=False)
            scores.append(rmse_validation(modele))
        ordre = np.argsort(scores)
        garder = max(1, math.ceil(len(candidats) / reduction)) if palier != paliers[-1] else 1
        print(f"  palier {palier:>4} arbres : {len(candidats):>2} candidats, "
              f"meilleur RMSE de validation {scores[ordre[0]]:.2f}")
        candidats = [candidats[i] for i in ordre[:garder]]
    return candidats[0]


def evaluer(data: TransferData, bras: str, domaine: DomainData, graine: int, params: dict, predire,
            n_arbres: int, duree_s: float) -> tuple[dict, pd.DataFrame]:
    """Une ligne de résultats (identifiants de la pipeline, réglages, coût et métriques du
    test) et la RUL prédite pour chaque moteur de test. ``predire`` prend des fenêtres
    mises à plat et renvoie la RUL en cycles."""
    cap = data.config.rul_cap
    test = domaine.test
    pred = np.asarray(predire(aplatir(test)), dtype=np.float32)
    ligne = {
        **data.run_info(),
        "modele": NOM,
        "bras": bras,
        "evalue_sur": domaine.name,
        "graine": graine,
        "variables": data.config.features,
        "rmse_val": rmse(domaine.val.y, predire(aplatir(domaine.val))),
        "n_arbres": n_arbres,
        "duree_s": round(duree_s, 1),
        "calcul": f"cpu ({os.cpu_count()} threads)",
        **{f"hp_{k}": v for k, v in params.items()},
        **evaluate(test.rul, pred, cap),
    }
    predictions = pd.DataFrame({
        "modele": NOM, "scenario": data.scenario, "bras": bras, "evalue_sur": domaine.name, "graine": graine,
        "moteur": test.unit, "dernier_cycle": test.end_cycle, "rul_reelle": test.rul, "rul_predite": pred,
    })
    return ligne, predictions


def entrainer_bras(data: TransferData, params: dict, graine: int) -> tuple[list[tuple[dict, pd.DataFrame]],
                                                                          XGBRegressor]:
    """Modèle source évalué sur la source, puis, avec une cible, les bras de transfert."""
    src, tgt = data.source, data.target
    source, duree_source = entrainer(params, src.train, src.val, graine)
    arbres_source = int(source.best_iteration + 1)
    evaluations = [evaluer(data, "source", src, graine, params, source.predict, arbres_source, duree_source)]
    if tgt is None:
        return evaluations, source

    evaluations.append(evaluer(data, "sans adaptation", tgt, graine, params, source.predict,
                               arbres_source, duree_source))
    if tgt.train is None:
        return evaluations, source
    X_tgt, y_tgt = aplatir(tgt.train), np.asarray(tgt.train.y)

    # Cible seule : petit modèle sur les moteurs du budget, arrêt anticipé sur la validation cible.
    cible, duree = entrainer(PETIT, tgt.train, tgt.val, graine, patience=30)
    evaluations.append(evaluer(data, "cible seule", tgt, graine, PETIT, cible.predict,
                               int(cible.best_iteration + 1), duree))

    # Fine-tuning : on poursuit le boosting du modèle source (pas de gel de couches avec des arbres).
    debut = time.perf_counter()
    affine = creer(AFFINAGE, graine, patience=None)
    affine.fit(X_tgt, y_tgt, xgb_model=source.get_booster()[:arbres_source], verbose=False)
    evaluations.append(evaluer(data, "fine-tuning", tgt, graine, AFFINAGE, affine.predict,
                               arbres_source + AFFINAGE["n_estimators"], time.perf_counter() - debut))

    # Correction résiduelle : un petit modèle apprend l'erreur du modèle source sur la cible.
    debut = time.perf_counter()
    residuel = creer(RESIDUEL, graine, patience=None)
    residuel.fit(X_tgt, y_tgt - source.predict(X_tgt), verbose=False)
    evaluations.append(evaluer(data, "correction résiduelle", tgt, graine, RESIDUEL,
                               lambda X: source.predict(X) + residuel.predict(X),
                               arbres_source + RESIDUEL["n_estimators"], time.perf_counter() - debut))

    # Source + cible pondéré : réentraînement sur l'union, cible surpondérée.
    debut = time.perf_counter()
    X_mix = np.vstack([aplatir(src.train), X_tgt])
    y_mix = np.concatenate([np.asarray(src.train.y), y_tgt])
    poids = np.concatenate([np.ones(len(src.train.y)), np.full(len(y_tgt), POIDS_CIBLE)])
    mixte = creer(PETIT, graine, patience=30)
    mixte.fit(X_mix, y_mix, sample_weight=poids, eval_set=[(aplatir(tgt.val), tgt.val.y)], verbose=False)
    evaluations.append(evaluer(data, "source + cible pondéré", tgt, graine, {**PETIT, "poids_cible": POIDS_CIBLE},
                               mixte.predict, int(mixte.best_iteration + 1), time.perf_counter() - debut))
    return evaluations, source


def afficher_importance(modele: XGBRegressor, data, n: int = 10) -> None:
    """Importance cumulée sur la fenêtre, par variable d'entrée (ordre aplati : cycle puis variable)."""
    fenetre, n_var = data.source.train.X.shape[1:3]
    importance = modele.feature_importances_.reshape(fenetre, n_var).sum(axis=0)
    noms = list(getattr(data, "feature_names", range(n_var)))
    print(f"\nTop {n} variables (importance cumulée sur {fenetre} cycles, modèle source) :")
    print(pd.Series(importance, index=noms).sort_values(ascending=False).head(n).round(3).to_string())


def lire_budget(texte: str) -> int | float | None:
    """'5' -> 5 moteurs, '0.1' -> 10 % du réservoir, 'tout' -> tout le réservoir."""
    if texte.lower() in ("tout", "all", "none"):
        return None
    return float(texte) if "." in texte else int(texte)


def lire_arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=f"{NOM} RUL sur C-MAPSS, données de la pipeline cmapss_tl.")
    p.add_argument("--source", default="FD001", choices=SUBSETS, help="jeu source (défaut : FD001)")
    p.add_argument("--cible", default=None, choices=SUBSETS, help="jeu cible ; omis = mono-domaine")
    p.add_argument("--budget", default="5", type=lire_budget,
                   help="moteurs cibles étiquetés : entier, fraction du réservoir, ou 'tout' (défaut : 5)")
    p.add_argument("--graine-fewshot", default=0, type=int, help="graine du tirage des moteurs cibles (défaut : 0)")
    p.add_argument("--graines", "--graines-modele", dest="graines", default=list(GRAINES_MODELE), type=int,
                   nargs="+", help="graines d'entraînement du modèle (défaut : 1 2 3)")
    p.add_argument("--recherche", action="store_true", help="lance le successive halving sur la source")
    p.add_argument("--params", default=None, help="fichier JSON d'hyperparamètres (sortie de --recherche)")
    p.add_argument("--sortie", default=str(DOSSIER), help=f"dossier des résultats (défaut : results/{DOSSIER.name})")
    args = p.parse_args()
    if args.recherche and args.params:
        p.error("--recherche et --params sont incompatibles.")
    return args


def choisir_params(args: argparse.Namespace, data, dossier: Path) -> dict:
    if args.recherche:
        print(f"Recherche d'hyperparamètres sur la validation de {args.source} (successive halving)")
        params = recherche(data)
        fichier = dossier / f"{args.source}_params.json"
        fichier.write_text(json.dumps(params, indent=1), encoding="utf-8")
        print(f"Écrit : {fichier}")
    elif args.params:
        params = json.loads(Path(args.params).read_text(encoding="utf-8"))
    else:
        params = dict(PARAMS_DEFAUT)
    print("Hyperparamètres :", params)
    return params


def main() -> None:
    args = lire_arguments()
    config = PipelineConfig(source=args.source, target=args.cible,
                            target_n_train=args.budget if args.cible else None,
                            fewshot_seed=args.graine_fewshot)
    data = build_transfer_data(config)
    print(data.summary().to_string(), "\n")

    scenario = data.scenario.replace("->", "-")
    if args.cible:
        scenario += f"_n{data.run_info()['n_target_engines']}_s{args.graine_fewshot}"
    dossier = Path(args.sortie)
    dossier.mkdir(parents=True, exist_ok=True)
    params = choisir_params(args, data, dossier)

    debut, lignes, predictions, modele_source = time.time(), [], [], None
    for graine in args.graines:
        evaluations, source = entrainer_bras(data, params, graine)
        modele_source = modele_source or source
        for ligne, preds in evaluations:
            lignes.append(ligne)
            predictions.append(preds)
        print(f"graine {graine} : " + " | ".join(f"{ligne['bras']} {ligne['rmse_capped']:.1f}"
                                                 for ligne, _ in evaluations))

    resultats = pd.DataFrame(lignes)
    resume = (resultats.groupby(["bras", "evalue_sur"], sort=False)[["rmse_capped", "mae_capped", "rmse_raw"]]
              .agg(["mean", "std"]).round(2))
    print(f"\nRésultats {NOM}, {scenario}, {len(args.graines)} graine(s) "
          f"({time.time() - debut:.0f} s)\n{'=' * 60}")
    print(resume.to_string())
    afficher_importance(modele_source, data)

    fichier_resultats = dossier / f"{scenario}_resultats.csv"
    fichier_predictions = dossier / f"{scenario}_predictions.csv"
    resultats.to_csv(fichier_resultats, index=False)
    pd.concat(predictions, ignore_index=True).to_csv(fichier_predictions, index=False)
    modele_source.save_model(dossier / f"{scenario}_source.json")
    print(f"\nÉcrit : {fichier_resultats}\n        {fichier_predictions}")


if __name__ == "__main__":
    main()
