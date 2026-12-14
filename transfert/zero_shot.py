"""A4.1 — Évaluation sans adaptation (zero-shot) FD001 -> FD002 / FD003 / FD004.

Pour chacun des cinq modèles retenus au Lot 3 (XGBoost, MLP, LSTM, TCN, Transformer) :

1. **Modèle source.** Entraîné sur FD001 avec les hyperparamètres et le protocole du Lot 3
   (mêmes données, mêmes graines 1, 2, 3, AdamW, 30 époques au plus, patience 7 ; arrêt à
   50 arbres sans progrès pour XGBoost). Le Lot 3 n'avait pas gardé les poids : ils sont
   réentraînés ici et enregistrés, et leur RMSE sur le test FD001 est comparé à celui du
   Lot 3 (contrôle de reproduction).
2. **Sans adaptation.** Le modèle source prédit le test de chaque cible, sans aucun moteur
   cible étiqueté. Seule la normalisation voit la cible : z-score par condition de vol
   ajusté sur les moteurs d'entraînement cibles *sans leur RUL* (``target_unlabeled``),
   car FD002 et FD004 volent dans 5 conditions que FD001 ne visite jamais. Pour FD003 (même
   condition que FD001), la normalisation par les statistiques source est aussi évaluée.
3. **Cible complète.** Référence de ce que l'architecture atteint avec toutes les données
   cibles : même recette, entraînée sur les moteurs d'entraînement cibles (80 %), arrêt
   anticipé sur les 20 % restants. Mêmes moteurs, même normalisation que la cible du 2.

Sorties dans results/lot4/zero_shot/ : zero_shot_resultats.csv (une ligne par modèle, graine,
bras et jeu évalué), zero_shot_predictions.csv (RUL prédite par moteur de test) ; poids dans
results/lot4/modeles_source/ et results/lot4/modeles_cible/ (non versionnés, reproductibles).

    python transfert/zero_shot.py                 # tout (reprend là où il s'est arrêté)
    python transfert/zero_shot.py --modeles lstm --workers 4
"""

from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
for _flux in (sys.stdout, sys.stderr):
    if hasattr(_flux, "reconfigure"):
        _flux.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cmapss_tl import build_transfer_data  # noqa: E402
from transfert.commun import (  # noqa: E402
    CIBLES, GRAINES, LOT4, MODELES, RUL_CAP, chemin_modele, ecrire_contexte, executer, metriques,
    module_modele, nombre_workers, par_cout_decroissant, params_lot3,
)

DOSSIER = LOT4 / "zero_shot"
PREFIXE = DOSSIER / "zero_shot"

# Coût relatif d'une époque par modèle (durées du Lot 3), pour lancer les tâches longues d'abord.
COUT_MODELE = {"xgb": 6.0, "tcn": 2.0, "lstm": 2.0, "transformer": 1.2, "mlp": 0.3}
COUT_DOMAINE = {"FD001": 1.0, "FD002": 2.6, "FD003": 1.2, "FD004": 3.0}


@lru_cache(maxsize=1)
def donnees(source: str, cible: str | None = None, stats_cible: str = "target_unlabeled"):
    if cible is None:
        return build_transfer_data(source=source)
    return build_transfer_data(source=source, target=cible, target_n_train=0, target_norm_stats=stats_cible)


# --------------------------------------------------------------------------------------
# Entraînement d'un modèle (recette du Lot 3) et prédiction
# --------------------------------------------------------------------------------------

def entrainer(nom: str, data, domaine, graine: int):
    """Entraîne le modèle ``nom`` sur ``domaine.train`` (arrêt anticipé sur ``domaine.val``).
    Renvoie ``(modele, predire, infos)`` où ``predire(WindowSet) -> RUL`` en cycles."""
    params = params_lot3(nom)
    if nom == "xgb":
        from xgboost import XGBRegressor
        xgb = module_modele("xgb")
        debut = time.perf_counter()
        # Même réglage que xgb.creer, mais sur un seul thread (plusieurs modèles tournent en parallèle).
        modele = XGBRegressor(early_stopping_rounds=xgb.PATIENCE, eval_metric="rmse", random_state=graine,
                              n_jobs=1, tree_method="hist", n_estimators=xgb.MAX_ARBRES, **params)
        modele.fit(xgb.aplatir(domaine.train), domaine.train.y,
                   eval_set=[(xgb.aplatir(domaine.val), domaine.val.y)], verbose=False)
        infos = {"n_arbres": int(modele.best_iteration + 1), "duree_s": time.perf_counter() - debut}
        return modele, (lambda ws: modele.predict(xgb.aplatir(ws))), infos

    from cmapss_tl.torch_utils import predict, seed_everything
    mod = module_modele(nom)
    seed_everything(graine)
    e = mod.Entrainement(mod.nouveau_modele(data, params, graine), params, domaine.train,
                         domaine.val, RUL_CAP, graine)
    e.epoques(30, patience=7)
    modele = e.meilleur_modele()
    infos = {"epoques": e.n_epoques, "meilleure_epoque": e.meilleure_epoque, "duree_s": e.duree_s,
             "n_parametres": sum(p.numel() for p in modele.parameters())}
    return modele, (lambda ws: predict(modele, ws, target_scale=RUL_CAP)), infos


def sauver(nom: str, modele, chemin: Path) -> None:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    if nom == "xgb":
        modele.save_model(chemin)
    else:
        import torch
        torch.save(modele.state_dict(), chemin)


def evaluer(tache: dict, bras: str, data, domaine, predire, infos: dict, stats: str) -> tuple[dict, pd.DataFrame]:
    test = domaine.test
    pred = np.asarray(predire(test), dtype=np.float64)
    ligne = {
        "tache": tache["tache"], "modele": MODELES[tache["modele"]], "bras": bras,
        "entraine_sur": tache["entraine_sur"], "evalue_sur": domaine.name, "graine": tache["graine"],
        "normalisation_cible": stats, "config_hash": data.config.hash(), "data_sha256": data.data_sha256[:12],
        "rmse_val": float(np.sqrt(np.mean((np.asarray(predire(domaine.val)) - domaine.val.y) ** 2))),
        **infos, **metriques(test.rul, pred),
    }
    predictions = pd.DataFrame({
        "tache": tache["tache"], "modele": ligne["modele"], "bras": bras, "evalue_sur": domaine.name,
        "graine": tache["graine"], "moteur": test.unit, "dernier_cycle": test.end_cycle,
        "rul_reelle": test.rul, "rul_predite": pred,
    })
    return ligne, predictions


def executer_tache(tache: dict) -> dict:
    nom, graine = tache["modele"], tache["graine"]
    lignes, predictions = [], []

    if tache["type"] == "source":
        data = donnees("FD001")
        modele, predire, infos = entrainer(nom, data, data.source, graine)
        sauver(nom, modele, chemin_modele(nom, "FD001", graine))
        evaluations = [evaluer(tache, "source", data, data.source, predire, infos, "-")]
        variantes = [(c, "target_unlabeled") for c in CIBLES] + [("FD003", "source")]
        for cible, stats in variantes:
            data_t = donnees("FD001", cible, stats)
            # Le modèle source doit voir la source normalisée comme à son entraînement.
            assert np.allclose(data_t.source.normalizer.mean_, data.source.normalizer.mean_, equal_nan=True)
            bras = "sans adaptation" if stats == "target_unlabeled" else "sans adaptation (normalisation source)"
            evaluations.append(evaluer(tache, bras, data_t, data_t.target, predire, infos, stats))
    else:
        cible = tache["entraine_sur"]
        data = donnees(cible)
        modele, predire, infos = entrainer(nom, data, data.source, graine)
        sauver(nom, modele, chemin_modele(nom, cible, graine, "modeles_cible"))
        evaluations = [evaluer(tache, "cible complète", data, data.source, predire, infos, "target_unlabeled")]

    for ligne, preds in evaluations:
        lignes.append(ligne)
        predictions.append(preds)
    return {"predictions": pd.concat(predictions, ignore_index=True), "resultats": pd.DataFrame(lignes)}


def lister_taches(modeles: list[str], graines: list[int]) -> list[dict]:
    taches = []
    for nom in modeles:
        for graine in graines:
            taches.append({"tache": f"{nom}|source|FD001|g{graine}", "type": "source", "modele": nom,
                           "entraine_sur": "FD001", "graine": graine,
                           "cout": COUT_MODELE[nom] * (COUT_DOMAINE["FD001"] + 0.3)})
            for cible in CIBLES:
                taches.append({"tache": f"{nom}|cible|{cible}|g{graine}", "type": "cible", "modele": nom,
                               "entraine_sur": cible, "graine": graine,
                               "cout": COUT_MODELE[nom] * COUT_DOMAINE[cible]})
    return par_cout_decroissant(taches)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--modeles", nargs="+", default=list(MODELES), choices=list(MODELES))
    p.add_argument("--graines", nargs="+", type=int, default=list(GRAINES))
    p.add_argument("--workers", type=int, default=None, help="processus parallèles (défaut : selon la mémoire)")
    args = p.parse_args()
    n = nombre_workers(args.workers)
    ecrire_contexte(DOSSIER / "execution", {"workers": n})
    executer(lister_taches(args.modeles, args.graines), executer_tache, PREFIXE, n)


if __name__ == "__main__":
    main()
