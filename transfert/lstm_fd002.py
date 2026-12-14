"""A4.2 à A4.4 — Transfert du LSTM de FD001 vers FD002 : fine-tuning, échantillonnage des
moteurs cibles et courbe de frugalité.

Le LSTM est celui du Lot 3 (biLSTM 3 couches de 32, tête dense 64 -> 32 -> 1, hyperparamètres
de results/lstm/FD001_params.json). Ses poids source sont ceux de transfert/zero_shot.py
(graines 1, 2, 3). Chaque expérience adapte le modèle avec ``n`` moteurs FD002 étiquetés.

Bras comparés (même architecture, même optimiseur AdamW, même cible RUL/125)
    cible seule   initialisation aléatoire, tout est appris sur les n moteurs ;
    FT complet    initialisation source, tous les poids réentraînés ;
    FT partiel    initialisation source, 2 premières couches LSTM gelées, 3e couche et tête réentraînées ;
    FT tête       initialisation source, LSTM gelé (mode évaluation), seule la tête est réentraînée.

Protocole
* Données : pipeline commune, FD002 normalisé par condition de vol avec les statistiques des
  208 moteurs d'entraînement sans leur RUL (``target_unlabeled``, comme en A4.1) ; 52 moteurs
  de validation cible fixes ; test officiel (259 moteurs, dernière fenêtre).
* Budget n (moteurs étiquetés) dans {1, 2, 5, 10, 20, 50, 100, 208}. Tirages emboîtés de
  cmapss_tl (``few_shot_units``) : 10 tirages pour n <= 20, 5 pour n = 50, 3 pour n = 100 (des
  tirages de 50 ou 100 moteurs parmi 208 se recouvrent largement), un seul à n = 208. Trois
  graines d'entraînement par tirage ; la graine g part du modèle source de graine g.
* Durée : au moins 30 époques et 500 pas d'optimisation (un moteur ne donne que 2 lots par
  époque). Validation toutes les k époques (k = premier entier tel que k époques >= 50 pas).
  n <= 20 : trajectoire complète, meilleure validation retenue ; n >= 50 : arrêt après 7
  validations sans progrès (protocole du Lot 3). Les RMSE de validation et de test sont
  enregistrés à chaque validation : le test ne sert jamais à choisir quoi que ce soit, il
  permet seulement d'évaluer ensuite un protocole sans validation cible (pas fixé à l'avance).
* Taux d'apprentissage : phase ``lr``, grille {1e-4, 3e-4, 1e-3, 3e-3} pour chaque bras, à
  n = 5 et n = 50, sur 3 tirages réservés (100 à 102, disjoints des tirages d'évaluation) ;
  la grille d'un bras est prolongée d'un cran (3e-5, 1e-2...) tant que son meilleur taux en est
  un bord ; on garde par bras le taux de plus faible RMSE de validation moyen.

Phases (``--phase``), à lancer dans l'ordre
    lr               sélection du taux d'apprentissage de chaque bras ;
    principal        courbe de frugalité, tirage aléatoire (A4.2, A4.3) ;
    echantillonnage  tirages stratifiés par régime de panne et par durée de vie, pour le bras de
                     fine-tuning retenu (A4.4) ; l'aléatoire de référence est celui de ``principal`` ;
    normalisation    normalisation cible ajustée sur les seuls n moteurs étiquetés (ablation).

Sorties dans results/lot4/lstm_fd002/<phase>_{resultats,predictions,trajectoires}.csv.

    python transfert/lstm_fd002.py --phase lr
    python transfert/lstm_fd002.py --phase principal --workers 6
"""

from __future__ import annotations

import os

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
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

from cmapss_tl import assign_conditions, build_transfer_data, few_shot_units, load_subset, rmse  # noqa: E402
from transfert.commun import (  # noqa: E402
    GRAINES, LOT4, RUL_CAP, chemin_modele, ecrire_contexte, executer, lire, metriques, nombre_workers,
    par_cout_decroissant, params_lot3, taches_faites,
)

DOSSIER = LOT4 / "lstm_fd002"
SOURCE, CIBLE = "FD001", "FD002"

BRAS = {  # nom -> (initialisation, parties gelées)
    "cible seule": ("aleatoire", "aucune"),
    "FT complet": ("source", "aucune"),
    "FT partiel": ("source", "lstm_bas"),
    "FT tête": ("source", "lstm"),
}
BRAS_FT = [b for b, (init, _) in BRAS.items() if init == "source"]

BUDGETS_FRUGAUX = (1, 2, 5, 10, 20)
TIRAGES_FRUGAUX = tuple(range(10))
TIRAGES_PAR_BUDGET = {**{n: TIRAGES_FRUGAUX for n in BUDGETS_FRUGAUX}, 50: tuple(range(5)), 100: tuple(range(3)),
                      208: (0,)}
GRILLE_LR = (1e-4, 3e-4, 1e-3, 3e-3)
ECHELLE_LR = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)  # prolongements possibles de la grille
BUDGETS_LR = (5, 50)
TIRAGES_LR = (100, 101, 102)
BUDGETS_STRATIFIES = (2, 5, 10, 20)

MIN_EPOQUES, MIN_PAS, PAS_ENTRE_VALIDATIONS, PATIENCE, BUDGET_PATIENCE = 30, 500, 50, 7, 50


# --------------------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------------------

@lru_cache(maxsize=2)
def donnees(stats_cible: str = "target_unlabeled", n: int | None = None, tirage: int = 0):
    """Données FD001 -> FD002. Avec ``target_unlabeled``, ``target.train`` contient les fenêtres
    des 208 moteurs du réservoir, dans lesquelles on sélectionne ensuite les moteurs du budget.
    Avec ``target``, la normalisation cible est ajustée sur les n moteurs tirés seulement."""
    data = build_transfer_data(source=SOURCE, target=CIBLE, target_norm_stats=stats_cible,
                               target_n_train=n, fewshot_seed=tirage)
    data.source.train = data.source.val = None  # inutiles ici (le modèle source est déjà entraîné)
    return data


@lru_cache(maxsize=1)
def descripteurs_moteurs() -> pd.DataFrame:
    """Durée de vie et condition de vol du dernier cycle (celui de la panne) de chaque moteur
    d'entraînement FD002."""
    train = load_subset(CIBLE).train.copy()
    train["condition"] = assign_conditions(train)
    dernier = train.sort_values("cycle").groupby("unit").tail(1).set_index("unit")
    return pd.DataFrame({"duree_de_vie": dernier["cycle"], "regime_panne": dernier["condition"]}).sort_index()


def tirer_moteurs(pool, n: int, tirage: int, methode: str) -> np.ndarray:
    """Les n moteurs étiquetés du tirage ``tirage``.

    ``aleatoire`` : tirage uniforme emboîté de la pipeline (identique à ``fewshot_seed``).
    ``duree_de_vie`` : les moteurs du réservoir sont rangés par durée de vie et découpés en n
    classes d'effectifs égaux ; un moteur est tiré au hasard dans chaque classe.
    ``regime_panne`` : strates = condition de vol du dernier cycle ; n est réparti entre les
    strates proportionnellement à leur taille (plus forts restes), puis tirage uniforme dans
    chaque strate.
    """
    pool = np.sort(np.asarray(pool))
    if n >= len(pool):
        return pool
    if methode == "aleatoire":
        return few_shot_units(pool, n, tirage)
    rng = np.random.RandomState(10_000 + tirage)
    desc = descripteurs_moteurs().loc[pool]
    if methode == "duree_de_vie":
        ordre = desc.sort_values(["duree_de_vie"], kind="stable").index.to_numpy()
        return np.sort([rng.choice(classe) for classe in np.array_split(ordre, n)])
    if methode == "regime_panne":
        strates = {k: g.index.to_numpy() for k, g in desc.groupby("regime_panne")}
        tailles = np.array([len(v) for v in strates.values()], dtype=float)
        quotas = n * tailles / tailles.sum()
        alloc = np.floor(quotas).astype(int)
        restes = quotas - alloc
        ordre = sorted(range(len(alloc)), key=lambda i: (-restes[i], rng.random_sample()))
        for i in ordre[: n - alloc.sum()]:
            alloc[i] += 1
        choix = [rng.choice(v, size=a, replace=False) for v, a in zip(strates.values(), alloc) if a > 0]
        return np.sort(np.concatenate(choix))
    raise ValueError(f"Méthode d'échantillonnage inconnue : {methode!r}")


# --------------------------------------------------------------------------------------
# Modèle et entraînement
# --------------------------------------------------------------------------------------

def creer_modele(bras: str, graine: int, n_variables: int):
    import torch
    from modeles.lstm import RULLSTM

    params = params_lot3("lstm")
    torch.manual_seed(graine)
    modele = RULLSTM(n_variables, hidden_size=params["hidden_size"], n_layers=params["n_layers"],
                     bidirectional=params["bidirectional"], dropout=params["dropout"])
    init, gel = BRAS[bras]
    if init == "source":
        modele.load_state_dict(torch.load(chemin_modele("lstm", SOURCE, graine), weights_only=True))
    derniere = f"_l{params['n_layers'] - 1}"
    for nom, p in modele.lstm.named_parameters():
        if gel == "lstm" or (gel == "lstm_bas" and not (nom.endswith(derniere) or nom.endswith(derniere + "_reverse"))):
            p.requires_grad_(False)
    return modele, params


def calendrier(n_fenetres: int, batch_size: int, budget: int) -> dict:
    pas_par_epoque = math.ceil(n_fenetres / batch_size)
    return {
        "max_epoques": max(MIN_EPOQUES, math.ceil(MIN_PAS / pas_par_epoque)),
        "valider_tous": max(1, math.ceil(PAS_ENTRE_VALIDATIONS / pas_par_epoque)),
        "patience": PATIENCE if budget >= BUDGET_PATIENCE else None,
        "pas_par_epoque": pas_par_epoque,
    }


def entrainer(modele, bras: str, params: dict, lr: float, train, val, test, graine: int, budget: int):
    """Entraîne ``modele`` sur ``train`` ; garde les poids de la meilleure validation.

    Mêmes conventions que modeles/lstm.py (Entrainement) : AdamW, MSE sur RUL/125, ordre des
    lots et dropout fixés par la graine. Les paramètres gelés ne sont pas donnés à
    l'optimiseur ; avec le LSTM entier gelé, il reste en mode évaluation (pas de dropout
    entre couches) et ne fait que fournir ses représentations à la tête."""
    import torch
    from torch import nn
    from cmapss_tl.torch_utils import make_loader, predict

    cal = calendrier(len(train), params["batch_size"], budget)
    entraines = [p for p in modele.parameters() if p.requires_grad]
    optimiseur = torch.optim.AdamW(entraines, lr=lr, weight_decay=params["weight_decay"])
    loader = make_loader(train, batch_size=params["batch_size"], shuffle=True, seed=graine, target_scale=RUL_CAP)
    torch.manual_seed(graine)
    lstm_gele = BRAS[bras][1] == "lstm"
    critere = nn.MSELoss()
    rul_test = np.minimum(test.rul, RUL_CAP)

    trajectoire, meilleur = [], {"rmse_val": float("inf"), "poids": None, "epoque": 0, "pas": 0}
    pas, sans_progres, debut = 0, 0, time.perf_counter()
    for epoque in range(1, cal["max_epoques"] + 1):
        modele.train()
        if lstm_gele:
            modele.lstm.eval()
        for xb, yb in loader:
            optimiseur.zero_grad()
            critere(modele(xb), yb).backward()
            optimiseur.step()
            pas += 1
        if epoque % cal["valider_tous"] and epoque != cal["max_epoques"]:
            continue
        pred_val = predict(modele, val, target_scale=RUL_CAP)
        if not np.isfinite(pred_val).all():
            break
        rmse_val = rmse(val.y, pred_val)
        rmse_test = rmse(rul_test, predict(modele, test, target_scale=RUL_CAP))
        trajectoire.append({"evaluation": len(trajectoire) + 1, "epoque": epoque, "pas": pas,
                            "rmse_val": rmse_val, "rmse_test": rmse_test})
        if rmse_val < meilleur["rmse_val"]:
            meilleur = {"rmse_val": rmse_val, "poids": copy.deepcopy(modele.state_dict()), "epoque": epoque, "pas": pas}
            sans_progres = 0
        else:
            sans_progres += 1
        if cal["patience"] is not None and sans_progres >= cal["patience"]:
            break
    if meilleur["poids"] is None:
        raise RuntimeError("Entraînement divergent dès la première validation.")
    modele.load_state_dict(meilleur["poids"])
    modele.eval()
    infos = {"epoques": epoque, "pas": pas, "meilleure_epoque": meilleur["epoque"], "meilleur_pas": meilleur["pas"],
             "rmse_val": meilleur["rmse_val"], "duree_s": round(time.perf_counter() - debut, 1),
             "n_parametres_entraines": sum(p.numel() for p in entraines), **cal}
    return modele, infos, pd.DataFrame(trajectoire)


# --------------------------------------------------------------------------------------
# Une expérience
# --------------------------------------------------------------------------------------

def executer_tache(tache: dict) -> dict:
    from cmapss_tl.torch_utils import predict, seed_everything

    bras, budget, tirage, graine = tache["bras"], tache["budget"], tache["tirage"], tache["graine"]
    stats = tache["normalisation_cible"]
    if stats == "target":
        data = donnees("target", budget, tirage)
        cible = data.target
        moteurs = np.asarray(cible.units["train"])
        attendu = tirer_moteurs(cible.units["pool"], budget, tirage, "aleatoire")
        assert np.array_equal(moteurs, attendu), "tirage différent de celui de la normalisation non étiquetée"
        train = cible.train
    else:
        data = donnees()
        cible = data.target
        moteurs = tirer_moteurs(cible.units["pool"], budget, tirage, tache["echantillonnage"])
        train = cible.train.select_units(moteurs)

    seed_everything(graine)
    modele, params = creer_modele(bras, graine, data.n_features)
    modele, infos, trajectoire = entrainer(modele, bras, params, tache["lr"], train, cible.val, cible.test,
                                           graine, budget)
    test = cible.test
    pred = predict(modele, test, target_scale=RUL_CAP)
    meta = {k: tache[k] for k in ("tache", "phase", "bras", "budget", "tirage", "graine", "echantillonnage",
                                  "normalisation_cible", "lr")}
    ligne = {**meta, "config_hash": data.config.hash(), "moteurs": "-".join(map(str, moteurs)),
             "n_fenetres": len(train), **infos, **metriques(test.rul, pred)}
    predictions = pd.DataFrame({"tache": tache["tache"], "moteur": test.unit, "dernier_cycle": test.end_cycle,
                                "rul_reelle": test.rul, "rul_predite": np.round(pred, 3)})
    trajectoire.insert(0, "tache", tache["tache"])
    return {"predictions": predictions, "trajectoires": trajectoire, "resultats": pd.DataFrame([ligne])}


def tache(phase: str, bras: str, budget: int, tirage: int, graine: int, lr: float,
          echantillonnage: str = "aleatoire", normalisation_cible: str = "target_unlabeled") -> dict:
    cle = f"{phase}|{bras}|n{budget}|t{tirage}|g{graine}|lr{lr:g}|{echantillonnage}|{normalisation_cible}"
    cout = (max(budget, 3) * 30 + 15) * (0.4 if BRAS[bras][1] == "lstm" else 1.0)
    return {"tache": cle, "phase": phase, "bras": bras, "budget": budget, "tirage": tirage, "graine": graine,
            "lr": lr, "echantillonnage": echantillonnage, "normalisation_cible": normalisation_cible, "cout": cout}


def validation_lr() -> pd.Series:
    """RMSE de validation moyen par (bras, taux) : moyenne sur les tirages, puis sur les budgets."""
    fichier = DOSSIER / "lr_resultats.csv"
    if not fichier.exists():
        return pd.Series(dtype=float)
    r = lire(DOSSIER / "lr", "resultats")
    return r.groupby(["bras", "lr", "budget"])["rmse_val"].mean().groupby(["bras", "lr"]).mean()


def grille_lr(bras: str) -> list[float]:
    """Grille de base, prolongée d'un cran de ECHELLE_LR tant que le meilleur taux de validation
    en est un bord : un optimum au bord de la grille n'est pas un optimum."""
    grille = list(GRILLE_LR)
    moyenne = validation_lr()
    while bras in moyenne.index.get_level_values(0):
        vus = moyenne[bras]
        if not all(any(abs(lr - v) < 1e-12 for v in vus.index) for lr in grille):
            break  # grille pas encore entièrement évaluée
        meilleur = float(vus.reindex([v for v in vus.index if any(abs(v - lr) < 1e-12 for lr in grille)]).idxmin())
        i = min(range(len(ECHELLE_LR)), key=lambda k: abs(ECHELLE_LR[k] - meilleur))
        if abs(meilleur - min(grille)) < 1e-12 and i > 0:
            grille.insert(0, ECHELLE_LR[i - 1])
        elif abs(meilleur - max(grille)) < 1e-12 and i < len(ECHELLE_LR) - 1:
            grille.append(ECHELLE_LR[i + 1])
        else:
            break
    return grille


def lr_choisis() -> dict[str, float]:
    fichier = DOSSIER / "lr_choisis.json"
    if not fichier.exists():
        sys.exit("Lancer d'abord --phase lr (sélection des taux d'apprentissage).")
    return json.loads(fichier.read_text(encoding="utf-8"))


def choisir_lr() -> dict[str, float]:
    """Par bras, le taux de plus faible RMSE de validation, moyenné sur les tirages puis sur les budgets."""
    moyenne = validation_lr()
    choix = {bras: float(moyenne[bras].idxmin()) for bras in BRAS if bras in moyenne.index.get_level_values(0)}
    print("RMSE de validation moyen (lignes : bras, colonnes : taux d'apprentissage)")
    print(moyenne.unstack().round(2).to_string())
    print(f"Taux retenus : {choix}")
    (DOSSIER / "lr_choisis.json").write_text(json.dumps(choix, indent=1, ensure_ascii=False), encoding="utf-8")
    return choix


def meilleur_bras_ft() -> str:
    """Le bras de fine-tuning de plus faible RMSE de validation moyen en régime frugal (n <= 20)."""
    r = lire(DOSSIER / "principal", "resultats")
    r = r[r["bras"].isin(BRAS_FT) & r["budget"].isin(BUDGETS_FRUGAUX)]
    moyenne = r.groupby(["bras", "budget"])["rmse_val"].mean().groupby("bras").mean()
    print(f"RMSE de validation moyen, n <= 20 :\n{moyenne.round(2).to_string()}")
    return str(moyenne.idxmin())


def lister_taches(phase: str, graines: list[int], bras_retenu: str | None) -> list[dict]:
    taches = []
    if phase == "lr":
        for bras in BRAS:
            for lr in grille_lr(bras):
                for budget in BUDGETS_LR:
                    for tirage in TIRAGES_LR:
                        taches.append(tache("lr", bras, budget, tirage, graines[0], lr))
        return par_cout_decroissant(taches)

    lrs = lr_choisis()
    if phase == "principal":
        for bras in BRAS:
            for budget, tirages in TIRAGES_PAR_BUDGET.items():
                for tirage in tirages:
                    for graine in graines:
                        taches.append(tache("principal", bras, budget, tirage, graine, lrs[bras]))
    elif phase == "echantillonnage":
        for methode in ("regime_panne", "duree_de_vie"):
            for budget in BUDGETS_STRATIFIES:
                for tirage in TIRAGES_FRUGAUX:
                    for graine in graines:
                        taches.append(tache("echantillonnage", bras_retenu, budget, tirage, graine, lrs[bras_retenu],
                                            echantillonnage=methode))
    elif phase == "normalisation":
        for budget in BUDGETS_FRUGAUX:
            for tirage in TIRAGES_FRUGAUX:
                for graine in graines:
                    taches.append(tache("normalisation", bras_retenu, budget, tirage, graine, lrs[bras_retenu],
                                        normalisation_cible="target"))
    return par_cout_decroissant(taches)


def main() -> None:
    p = argparse.ArgumentParser(description="Transfert du LSTM FD001 -> FD002 (Lot 4).")
    p.add_argument("--phase", required=True, choices=["lr", "principal", "echantillonnage", "normalisation"])
    p.add_argument("--graines", nargs="+", type=int, default=list(GRAINES))
    p.add_argument("--bras", default=None, choices=BRAS_FT,
                   help="bras de fine-tuning des phases echantillonnage et normalisation "
                        "(défaut : meilleur RMSE de validation de la phase principale)")
    p.add_argument("--workers", type=int, default=None, help="processus parallèles (défaut : selon la mémoire)")
    args = p.parse_args()

    for graine in args.graines:
        if not chemin_modele("lstm", SOURCE, graine).exists():
            sys.exit(f"Modèle source absent : {chemin_modele('lstm', SOURCE, graine)}. "
                     "Lancer d'abord transfert/zero_shot.py --modeles lstm.")
    bras_retenu = args.bras
    if args.phase in ("echantillonnage", "normalisation") and bras_retenu is None:
        bras_retenu = meilleur_bras_ft()
        print(f"Bras de fine-tuning retenu : {bras_retenu}")

    n = nombre_workers(args.workers)
    ecrire_contexte(DOSSIER / "execution", {"phase": args.phase, "workers": n, "bras_retenu": bras_retenu})
    if args.phase != "lr":
        executer(lister_taches(args.phase, args.graines, bras_retenu), executer_tache, DOSSIER / args.phase, n)
        return
    # La grille d'un bras s'allonge si son optimum tombe sur un bord : on relance jusqu'à ce que
    # chaque bras ait un optimum intérieur (ou atteigne le bout de ECHELLE_LR).
    while True:
        taches = lister_taches("lr", args.graines, None)
        faites = taches_faites(DOSSIER / "lr_resultats.csv")
        if all(t["tache"] in faites for t in taches):
            break
        executer(taches, executer_tache, DOSSIER / "lr", n)
    choisir_lr()


if __name__ == "__main__":
    main()
