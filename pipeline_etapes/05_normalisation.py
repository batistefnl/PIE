"""Étape 5 - Normalisation z-score par condition de vol.

Dans FD002/FD004, la condition de vol fait bouger les capteurs bien plus que la
dégradation. On centre-réduit donc chaque capteur séparément pour chaque condition. Les
statistiques sont ajustées sur les moteurs d'entraînement uniquement :

- source : les moteurs train de la source ;
- cible : selon `target_norm_stats`, les seuls moteurs du budget few-shot ("target",
  défaut), tous les moteurs du réservoir sans leurs étiquettes ("target_unlabeled"), ou
  les statistiques de la source ("source", impossible si la cible a des conditions que la
  source ne visite pas, p. ex. FD001 -> FD002).

Utilisation : python pipeline_etapes/05_normalisation.py --source FD001 --cible FD002 --budget 5
"""

import _commun
from cmapss_tl import Normalizer, PipelineConfig, assign_conditions, few_shot_units, load_subset, split_units

VARIABLES = PipelineConfig().feature_columns  # par défaut : les 24 colonnes

import numpy as np
import pandas as pd


def charger(jeu: str) -> pd.DataFrame:
    train = load_subset(jeu).train
    return train.assign(condition=assign_conditions(train))


def main() -> None:
    args = _commun.parser(__doc__, budget=True).parse_args()

    _commun.titre(f"Étape 5 - Normalisation par condition ({args.source} -> {args.cible})")
    source = charger(args.source)
    src_train, _ = split_units(source["unit"].unique(), 0.2, 42)
    norm_source = Normalizer("condition", VARIABLES).fit(source[source["unit"].isin(src_train)])
    print(f"Normaliseur source ajusté sur {len(src_train)} moteurs, "
          f"conditions couvertes : {norm_source.fitted_conditions}")

    cible = charger(args.cible)
    reservoir, _ = split_units(cible["unit"].unique(), 0.2, 42)
    n = len(reservoir) if args.budget is None else args.budget
    if isinstance(n, float):
        n = max(1, round(n * len(reservoir)))
    budget = few_shot_units(reservoir, n, args.graine_fewshot)
    lignes_budget = cible[cible["unit"].isin(budget)]
    norm_cible = Normalizer("condition", VARIABLES).fit(lignes_budget)
    print(f"Normaliseur cible ajusté sur les {len(budget)} moteurs du budget, "
          f"conditions couvertes : {norm_cible.fitted_conditions}")

    _commun.titre(f"Capteur s4 de la cible {args.cible}, avant et après normalisation")
    normalise = norm_cible.transform(lignes_budget)
    lignes = []
    for c in sorted(lignes_budget["condition"].unique()):
        brut = lignes_budget.loc[lignes_budget["condition"] == c, "s4"]
        apres = normalise.loc[normalise["condition"] == c, "s4"]
        lignes.append({"condition": c, "cycles": len(brut), "moyenne brute": brut.mean(),
                       "écart-type brut": brut.std(ddof=0), "moyenne normalisée": apres.mean(),
                       "écart-type normalisé": apres.std(ddof=0)})
    _commun.afficher(pd.DataFrame(lignes).set_index("condition").round(3))
    print(f"\nÉcart-type de s4 toutes conditions confondues : brut {lignes_budget['s4'].std(ddof=0):.2f}, "
          f"normalisé {normalise['s4'].std(ddof=0):.2f}")

    _commun.titre("Statistiques de la source appliquées à la cible ?")
    try:
        norm_source.transform(cible)
        print("Possible : la source couvre toutes les conditions de la cible.")
    except ValueError as erreur:
        print("Impossible :", erreur)
    assert np.isfinite(normalise[VARIABLES].to_numpy()).all()


if __name__ == "__main__":
    main()
