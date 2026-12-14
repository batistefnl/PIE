"""Outils communs aux scripts du Lot 4 : chemins, modèles du Lot 3, métriques, exécution
parallèle reprenable et traçabilité des exécutions.

Les modèles sont ceux de modeles/ (mêmes classes, mêmes hyperparamètres que le Lot 3, lus
dans results/<modele>/FD001_params.json) : le Lot 4 n'en modifie aucun. Ses résultats sont
écrits à part, dans results/lot4/, pour ne jamais se mélanger à ceux du Lot 3.
"""

from __future__ import annotations

import ctypes
import importlib
import json
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cmapss_tl import PipelineConfig, evaluate  # noqa: E402

LOT4 = RACINE / "results" / "lot4"
RUL_CAP = PipelineConfig().rul_cap
SEUIL_CRITIQUE = 50.0
GRAINES = (1, 2, 3)
CIBLES = ("FD002", "FD003", "FD004")

# Dossier des résultats du Lot 3 -> nom affiché.
MODELES = {"xgb": "XGBoost", "mlp": "MLP", "lstm": "LSTM", "tcn": "TCN", "transformer": "Transformer"}
RESEAUX = ("mlp", "lstm", "tcn", "transformer")


def module_modele(nom: str):
    """Le script du modèle dans modeles/ (classes, entraînement et réglages du Lot 3)."""
    return importlib.import_module(f"modeles.{nom}")


def params_lot3(nom: str) -> dict:
    """Hyperparamètres retenus au Lot 3 par successive halving sur la validation FD001."""
    return json.loads((RACINE / "results" / nom / "FD001_params.json").read_text(encoding="utf-8"))


def chemin_modele(nom: str, domaine: str, graine: int, dossier: str = "modeles_source") -> Path:
    extension = "json" if nom == "xgb" else "pt"
    return LOT4 / dossier / nom / f"{domaine}_graine{graine}.{extension}"


def metriques(rul_reelle, rul_predite) -> dict:
    """RMSE et MAE du benchmark (RUL plafonnée et brute), RMSE des moteurs proches de la panne
    (RUL réelle <= 50) et biais (prédit - réel, sur la RUL plafonnée)."""
    rul_reelle = np.asarray(rul_reelle, dtype=np.float64)
    rul_predite = np.asarray(rul_predite, dtype=np.float64)
    erreur = rul_predite - np.minimum(rul_reelle, RUL_CAP)
    critiques = erreur[rul_reelle <= SEUIL_CRITIQUE]
    return {
        **evaluate(rul_reelle, rul_predite, RUL_CAP),
        "rmse_critique": float(np.sqrt(np.mean(critiques ** 2))) if len(critiques) else np.nan,
        "biais": float(erreur.mean()),
    }


# --------------------------------------------------------------------------------------
# Exécution
# --------------------------------------------------------------------------------------

def empecher_veille() -> None:
    """Empêche la mise en veille automatique de Windows tant que le processus tourne
    (sans toucher aux réglages d'alimentation)."""
    if platform.system() == "Windows":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def _sortie_commande(commande: list[str]) -> str:
    try:
        return subprocess.run(commande, cwd=RACINE, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def ecrire_contexte(dossier: Path, extra: dict | None = None) -> None:
    """Commande, commit, état du dépôt, versions et machine : de quoi refaire l'exécution."""
    import torch
    import xgboost

    dossier.mkdir(parents=True, exist_ok=True)
    contexte = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "commande": " ".join([Path(sys.executable).name, *sys.argv]),
        "commit": _sortie_commande(["git", "rev-parse", "HEAD"]),
        "fichiers_modifies": _sortie_commande(["git", "status", "--porcelain"]).splitlines(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "xgboost": xgboost.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "machine": platform.processor() or platform.machine(),
        "systeme": platform.platform(),
        "threads_par_processus": int(os.environ.get("OMP_NUM_THREADS", "0")) or None,
        **(extra or {}),
    }
    nom = f"contexte_{datetime.now():%Y%m%d_%H%M%S}.json"
    (dossier / nom).write_text(json.dumps(contexte, indent=1, ensure_ascii=False), encoding="utf-8")


def taches_faites(fichier_resultats: Path) -> set[str]:
    if not fichier_resultats.exists():
        return set()
    return set(pd.read_csv(fichier_resultats, usecols=["tache"], on_bad_lines="skip")["tache"].astype(str))


def _ajouter(df: pd.DataFrame, fichier: Path) -> None:
    """Ajoute ``df`` à ``fichier`` en alignant ses colonnes sur l'en-tête existant (les tâches
    n'ont pas toutes les mêmes colonnes : arbres pour XGBoost, époques pour les réseaux)."""
    if df is None or df.empty:
        return
    if not fichier.exists():
        df.to_csv(fichier, index=False)
        return
    entete = pd.read_csv(fichier, nrows=0).columns.tolist()
    if set(df.columns) <= set(entete):
        df.reindex(columns=entete).to_csv(fichier, mode="a", header=False, index=False)
    else:
        pd.concat([pd.read_csv(fichier), df], ignore_index=True).to_csv(fichier, index=False)


def _initialiser_worker() -> None:
    import torch
    torch.set_num_threads(1)


def _appel_protege(arguments: tuple[Callable[[dict], dict], dict]) -> dict:
    """Une tâche en échec renvoie son erreur au lieu d'arrêter toutes les autres."""
    fonction, tache = arguments
    try:
        return fonction(tache)
    except Exception:  # noqa: BLE001
        import traceback
        return {"erreur": f"{tache['tache']}\n{traceback.format_exc()}"}


def executer(taches: list[dict], fonction: Callable[[dict], dict], prefixe: Path, n_workers: int) -> None:
    """Exécute ``fonction(tache)`` pour chaque tâche pas encore faite, en parallèle.

    Chaque tâche a une clé unique ``tache`` ; ``fonction`` renvoie un dictionnaire de
    tableaux (``resultats``, ``predictions``, ``trajectoires``...), ajoutés au fur et à
    mesure à ``<prefixe>_<nom>.csv``. La ligne de ``resultats`` est écrite en dernier : elle
    marque la tâche comme faite, et une exécution interrompue reprend là où elle s'est
    arrêtée. Les tâches sont données dans l'ordre (les plus longues d'abord).
    """
    prefixe.parent.mkdir(parents=True, exist_ok=True)
    fichier_resultats = Path(f"{prefixe}_resultats.csv")
    faites = taches_faites(fichier_resultats)
    a_faire = [t for t in taches if t["tache"] not in faites]
    print(f"{len(taches)} tâches, {len(taches) - len(a_faire)} déjà faites, {len(a_faire)} à faire "
          f"({n_workers} processus)", flush=True)
    if not a_faire:
        return
    empecher_veille()
    debut = time.time()
    contexte = mp.get_context("spawn")
    n_erreurs = 0
    with contexte.Pool(n_workers, initializer=_initialiser_worker) as pool:
        appels = [(fonction, t) for t in a_faire]
        for i, sortie in enumerate(pool.imap_unordered(_appel_protege, appels), start=1):
            if "erreur" in sortie:
                n_erreurs += 1
                with open(f"{prefixe}_erreurs.txt", "a", encoding="utf-8") as f:
                    f.write(sortie["erreur"] + "\n")
                print(f"[{i}/{len(a_faire)}] ÉCHEC {sortie['erreur'].splitlines()[0]} "
                      f"(détail dans {prefixe.name}_erreurs.txt)", flush=True)
                continue
            for nom, df in sortie.items():
                if nom != "resultats":
                    _ajouter(df, Path(f"{prefixe}_{nom}.csv"))
            _ajouter(sortie["resultats"], fichier_resultats)
            ecoule = time.time() - debut
            reste = ecoule / i * (len(a_faire) - i)
            premiere = sortie["resultats"].iloc[0]
            print(f"[{i}/{len(a_faire)}] {premiere['tache']} | RMSE test {premiere['rmse_capped']:.2f} | "
                  f"{ecoule / 60:.1f} min écoulées, ~{reste / 60:.0f} min restantes", flush=True)
    if n_erreurs:
        print(f"{n_erreurs} tâche(s) en échec : relancer la même commande pour les reprendre.", flush=True)


def lire(prefixe: Path, nom: str) -> pd.DataFrame:
    """Un tableau écrit par :func:`executer`, limité aux tâches terminées, sans doublon."""
    fichier = Path(f"{prefixe}_{nom}.csv")
    df = pd.read_csv(fichier, on_bad_lines="skip")
    if nom != "resultats":
        faites = taches_faites(Path(f"{prefixe}_resultats.csv"))
        df = df[df["tache"].astype(str).isin(faites)]
    cles = [c for c in ("tache", "bras", "evalue_sur", "moteur", "evaluation") if c in df.columns]
    return df.drop_duplicates(cles, keep="last").reset_index(drop=True)


def nombre_workers(demande: int | None, memoire_par_worker_go: float = 0.6) -> int:
    """Processus parallèles : la demande, sinon autant que la mémoire libre et les cœurs le permettent."""
    if demande:
        return demande
    libre_go = 2.0
    if platform.system() == "Windows":
        class _Etat(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        etat = _Etat()
        etat.dwLength = ctypes.sizeof(_Etat)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(etat))
        libre_go = etat.ullAvailPhys / 1024 ** 3
    coeurs = max(1, (os.cpu_count() or 2) - 2)
    return max(1, min(coeurs, int(libre_go // memoire_par_worker_go)))


def par_cout_decroissant(taches: Iterable[dict]) -> list[dict]:
    return sorted(taches, key=lambda t: -t.get("cout", 0.0))
