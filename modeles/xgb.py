"""XGBoost pour prédire la RUL sur C-MAPSS, branché sur la pipeline commune (cmapss_tl).

"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import numpy as np  
import pandas as pd 
from xgboost import XGBRegressor  

from cmapss_tl import SUBSETS, PipelineConfig, build_transfer_data, evaluate  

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


def entrainer(params: dict, train, val, graine: int, patience: int | None = PATIENCE) -> XGBRegressor:
    """Entraîne sur `train`, arrêt anticipé sur le RMSE de `val` (cibles plafonnées à 125)."""
    modele = creer(params, graine, patience)
    modele.fit(aplatir(train), train.y, eval_set=[(aplatir(val), val.y)], verbose=False)
    return modele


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


def chemin_params(source: str, dossier: Path) -> Path:
    return dossier / f"xgb_{source}_params.json"


def mesurer(test, prediction, config) -> dict:
    return evaluate(test.rul, prediction, config.rul_cap)


def bras_mono_domaine(data, params, graine) -> tuple[list[dict], XGBRegressor]:
    modele = entrainer(params, data.source.train, data.source.val, graine)
    test = data.source.test
    resultat = {"bras": "mono-domaine", "n_arbres": int(modele.best_iteration + 1),
                **mesurer(test, modele.predict(aplatir(test)), data.config)}
    return [resultat], modele


def bras_transfert(data, params, graine) -> tuple[list[dict], XGBRegressor]:
    config, src, tgt = data.config, data.source, data.target
    X_test = aplatir(tgt.test)
    X_tgt, y_tgt = aplatir(tgt.train), np.asarray(tgt.train.y)

    source = entrainer(params, src.train, src.val, graine)
    arbres_source = int(source.best_iteration + 1)
    resultats = [{"bras": "source seule", "n_arbres": arbres_source,
                  **mesurer(tgt.test, source.predict(X_test), config)}]

    # Cible seule : petit modèle sur les moteurs du budget, arrêt anticipé sur la validation cible.
    m = entrainer(PETIT, tgt.train, tgt.val, graine, patience=30)
    resultats.append({"bras": "cible seule", "n_arbres": int(m.best_iteration + 1),
                      **mesurer(tgt.test, m.predict(X_test), config)})

    # Fine-tuning : on poursuit le boosting du modèle source (pas de gel de couches avec des arbres).
    booster = source.get_booster()[:arbres_source]
    m = creer(AFFINAGE, graine, patience=None)
    m.fit(X_tgt, y_tgt, xgb_model=booster, verbose=False)
    resultats.append({"bras": "fine-tuning (+arbres)", "n_arbres": arbres_source + AFFINAGE["n_estimators"],
                      **mesurer(tgt.test, m.predict(X_test), config)})

    # Correction résiduelle : un petit modèle apprend l'erreur du modèle source sur la cible.
    m = creer(RESIDUEL, graine, patience=None)
    m.fit(X_tgt, y_tgt - source.predict(X_tgt), verbose=False)
    resultats.append({"bras": "correction résiduelle", "n_arbres": arbres_source + RESIDUEL["n_estimators"],
                      **mesurer(tgt.test, source.predict(X_test) + m.predict(X_test), config)})

    # Source + cible pondéré : réentraînement sur l'union, cible surpondérée.
    X_mix = np.vstack([aplatir(src.train), X_tgt])
    y_mix = np.concatenate([np.asarray(src.train.y), y_tgt])
    poids = np.concatenate([np.ones(len(src.train.y)), np.full(len(y_tgt), POIDS_CIBLE)])
    m = creer(PETIT, graine, patience=30)
    m.fit(X_mix, y_mix, sample_weight=poids, eval_set=[(aplatir(tgt.val), tgt.val.y)], verbose=False)
    resultats.append({"bras": "source + cible pondéré", "n_arbres": int(m.best_iteration + 1),
                      **mesurer(tgt.test, m.predict(X_test), config)})
    return resultats, source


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
    p = argparse.ArgumentParser(description="XGBoost sur la pipeline C-MAPSS (cmapss_tl).")
    p.add_argument("--source", default="FD001", choices=SUBSETS, help="jeu source (défaut : FD001)")
    p.add_argument("--cible", default=None, choices=SUBSETS, help="jeu cible ; omis = mono-domaine")
    p.add_argument("--budget", default="5", type=lire_budget,
                   help="moteurs cibles étiquetés : entier, fraction du réservoir, ou 'tout' (défaut : 5)")
    p.add_argument("--graine-fewshot", default=0, type=int, help="graine du tirage des moteurs cibles (défaut : 0)")
    p.add_argument("--graines-modele", default=list(GRAINES_MODELE), type=int, nargs="+",
                   help="graines d'entraînement du modèle (défaut : 1 2 3)")
    p.add_argument("--recherche", action="store_true", help="lance le successive halving sur la source")
    p.add_argument("--params", default=None, help="fichier JSON d'hyperparamètres (sortie de --recherche)")
    p.add_argument("--sortie", default=str(RACINE / "sorties"), help="dossier de sortie")
    return p.parse_args()


def choisir_params(args: argparse.Namespace, data) -> dict:
    dossier = Path(args.sortie)
    if args.recherche:
        print(f"Recherche d'hyperparamètres sur la validation de {args.source} (successive halving)")
        params = recherche(data)
        dossier.mkdir(parents=True, exist_ok=True)
        chemin_params(args.source, dossier).write_text(json.dumps(params, indent=1), encoding="utf-8")
        print(f"Écrit : {chemin_params(args.source, dossier)}")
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
    params = choisir_params(args, data)

    debut, lignes, modele_source = time.time(), [], None
    for graine in args.graines_modele:
        bras = bras_transfert if args.cible else bras_mono_domaine
        resultats, source = bras(data, params, graine)
        modele_source = modele_source or source
        for r in resultats:
            lignes.append({**data.run_info(), "graine_modele": graine, **r})
        print(f"graine {graine} : " + " | ".join(f"{r['bras']} {r['rmse_capped']:.1f}" for r in resultats))

    table = pd.DataFrame(lignes)
    resume = (table.groupby("bras", sort=False)[["rmse_capped", "mae_capped", "rmse_raw"]]
              .agg(["mean", "std"]).round(2))
    scenario = f"{args.source}-{args.cible}" if args.cible else args.source
    print(f"\nRésultats XGBoost, {scenario}, {len(args.graines_modele)} graine(s) "
          f"({time.time() - debut:.0f} s)\n{'=' * 60}")
    print(resume.to_string())
    afficher_importance(modele_source, data)

    dossier = Path(args.sortie)
    dossier.mkdir(parents=True, exist_ok=True)
    nom = f"xgb_{scenario}" + (f"_n{data.run_info()['n_target_engines']}_s{args.graine_fewshot}" if args.cible else "")
    table.to_csv(dossier / f"{nom}_resultats.csv", index=False)
    modele_source.save_model(dossier / f"{nom}_source.json")
    print(f"\nÉcrit : {dossier / (nom + '_resultats.csv')}")


if __name__ == "__main__":
    main()
