"""Exécute toute la pipeline pour un scénario et exporte les tableaux (.npz) et leur description (.json).

Pour ceux qui préfèrent charger des fichiers plutôt qu'importer le package. Le .npz
contient, pour chaque jeu (source_train, source_val, source_test, target_train,
target_val, target_test) : X (fenêtres, T, F), y (RUL plafonnée), rul (RUL réelle),
unit, end_cycle et n_pad. Le .json contient la configuration, les empreintes et les
numéros des moteurs de chaque jeu.

Exemples :
    python pipeline_etapes/executer_pipeline.py --source FD001
    python pipeline_etapes/executer_pipeline.py --source FD001 --cible FD002 --budget 5 --graine-fewshot 0

Relire les tableaux :
    d = numpy.load("sorties/FD001-FD002_n5_s0.npz")
    X, y = d["source_train_X"], d["source_train_y"]
"""

import argparse
import json
from pathlib import Path

import _commun
import cmapss_tl
from cmapss_tl import SUBSETS, PipelineConfig, build_transfer_data

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description="Exécute la pipeline C-MAPSS et exporte les tableaux.")
    p.add_argument("--source", default="FD001", choices=SUBSETS)
    p.add_argument("--cible", default=None, choices=SUBSETS, help="omettre pour une expérience mono-domaine")
    p.add_argument("--budget", default="tout", type=_commun.lire_budget,
                   help="moteurs cibles étiquetés : entier, fraction du réservoir, ou 'tout'")
    p.add_argument("--graine-fewshot", default=0, type=int)
    p.add_argument("--variables", default="sensors14", choices=["sensors14", "sensors21", "all24"])
    p.add_argument("--normalisation", default="condition", choices=["condition", "global", "none"])
    p.add_argument("--stats-cible", default="target", choices=["target", "target_unlabeled", "source"])
    p.add_argument("--fenetre", default=30, type=int)
    p.add_argument("--plafond", default=125.0, type=float, help="plafond de RUL (0 pour aucun)")
    p.add_argument("--sortie", default=str(_commun.RACINE / "sorties"), help="dossier de sortie")
    args = p.parse_args()

    config = PipelineConfig(
        source=args.source, target=args.cible, features=args.variables,
        normalization=args.normalisation, target_norm_stats=args.stats_cible,
        window=args.fenetre, rul_cap=args.plafond or None,
        target_n_train=args.budget if args.cible else None, fewshot_seed=args.graine_fewshot,
    )
    data = build_transfer_data(config)

    nom = data.scenario.replace("->", "-")
    if args.cible:
        nom += f"_n{data.run_info()['n_target_engines']}_s{args.graine_fewshot}"
    sortie = Path(args.sortie)
    sortie.mkdir(parents=True, exist_ok=True)

    tableaux = {}
    for dom in data.domains():
        for split, ws in dom.splits().items():
            for champ in ("X", "y", "rul", "unit", "end_cycle", "n_pad"):
                tableaux[f"{dom.role}_{split}_{champ}"] = getattr(ws, champ)
    np.savez_compressed(sortie / f"{nom}.npz", **tableaux)

    description = {
        "cmapss_tl": cmapss_tl.__version__,
        "run_info": data.run_info(),
        "config": config.to_dict(),
        "feature_names": data.feature_names,
        "normalizer_fitted_on": {d.role: d.normalizer_fitted_on for d in data.domains()},
        "split_units": data.split_units(),
    }
    (sortie / f"{nom}.json").write_text(json.dumps(description, indent=1, ensure_ascii=False),
                                        encoding="utf-8")

    _commun.afficher(data.summary())
    print(f"\nÉcrit : {sortie / (nom + '.npz')}")
    print(f"Écrit : {sortie / (nom + '.json')}")


if __name__ == "__main__":
    main()
