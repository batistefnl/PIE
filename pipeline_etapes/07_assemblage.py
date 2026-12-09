"""Étape 7 - Assemblage : les étapes 1 à 6 en un seul appel, `build_transfer_data`.

Ce script enchaîne d'abord les étapes à la main (chargement, conditions, découpage,
normalisation, fenêtres), puis vérifie que `build_transfer_data` produit exactement les
mêmes tableaux. Dans un notebook de modèle, on n'utilise que l'appel unique.

Utilisation : python pipeline_etapes/07_assemblage.py --source FD001 --cible FD002 --budget 5
"""

import _commun
from cmapss_tl import (
    SENSORS_14, Normalizer, PipelineConfig, assign_conditions, build_transfer_data,
    few_shot_units, load_subset, make_windows, split_units,
)

import numpy as np


def main() -> None:
    args = _commun.parser(__doc__, budget=True).parse_args()
    config = PipelineConfig(source=args.source, target=args.cible,
                            target_n_train=args.budget, fewshot_seed=args.graine_fewshot)

    _commun.titre(f"Étape 7 - Enchaînement manuel des étapes ({config.source} -> {config.target})")
    # Étapes 1 et 2 : chargement et conditions de vol.
    src, tgt = load_subset(config.source), load_subset(config.target)
    src_train_df = src.train.assign(condition=assign_conditions(src.train))
    src_test_df = src.test.assign(condition=assign_conditions(src.test))
    tgt_train_df = tgt.train.assign(condition=assign_conditions(tgt.train))
    tgt_test_df = tgt.test.assign(condition=assign_conditions(tgt.test))
    # Étape 3 : variables.
    variables = config.feature_columns
    # Étape 4 : découpage par moteur.
    src_train, src_val = split_units(src_train_df["unit"].unique(), config.val_fraction, config.split_seed)
    reservoir, tgt_val = split_units(tgt_train_df["unit"].unique(), config.target_val_fraction,
                                     config.split_seed)
    n = len(reservoir) if config.target_n_train is None else config.target_n_train
    if isinstance(n, float):
        n = max(1, round(n * len(reservoir)))
    tgt_train = few_shot_units(reservoir, n, config.fewshot_seed)
    # Étape 5 : normalisation ajustée sur les moteurs d'entraînement.
    norm_src = Normalizer(config.normalization, variables).fit(src_train_df[src_train_df["unit"].isin(src_train)])
    norm_tgt = Normalizer(config.normalization, variables).fit(tgt_train_df[tgt_train_df["unit"].isin(tgt_train)])

    # Étape 6 : fenêtres.
    def fenetres(df, norm, moteurs=None, **kw):
        if moteurs is not None:
            df = df[df["unit"].isin(moteurs)]
        return make_windows(norm.transform(df), variables, config.window, rul_cap=config.rul_cap, **kw)

    manuel = {
        "source train": fenetres(src_train_df, norm_src, src_train),
        "source val": fenetres(src_train_df, norm_src, src_val),
        "source test": fenetres(src_test_df, norm_src, last_only=True, pad=config.pad),
        "cible train": fenetres(tgt_train_df, norm_tgt, tgt_train),
        "cible val": fenetres(tgt_train_df, norm_tgt, tgt_val),
        "cible test": fenetres(tgt_test_df, norm_tgt, last_only=True, pad=config.pad),
    }
    for nom, ws in manuel.items():
        print(f"{nom:<13} X {ws.X.shape}")

    _commun.titre("Même résultat en un appel : build_transfer_data(config)")
    data = build_transfer_data(config)
    automatique = {
        "source train": data.source.train, "source val": data.source.val, "source test": data.source.test,
        "cible train": data.target.train, "cible val": data.target.val, "cible test": data.target.test,
    }
    for nom, ws in manuel.items():
        assert np.array_equal(ws.X, automatique[nom].X), nom
        assert np.array_equal(ws.y, automatique[nom].y), nom
        assert np.array_equal(ws.unit, automatique[nom].unit), nom
    print("Les six jeux sont identiques à ceux de l'enchaînement manuel.\n")
    _commun.afficher(data.summary())
    print("\nIdentifiants à stocker avec chaque résultat :", data.run_info())


if __name__ == "__main__":
    main()
