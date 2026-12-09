"""Étape 4 - Découpage par moteur : train / validation et budget few-shot de la cible.

Les fenêtres d'un même moteur sont très corrélées : on découpe par moteur, jamais par
fenêtre.

- Source : moteurs d'entraînement répartis en train (80 %) et validation (20 %).
- Cible : moteurs d'entraînement répartis en une validation fixe (20 %) et un réservoir ;
  les moteurs étiquetés du budget few-shot sont tirés dans le réservoir.
- Test : le fichier de test officiel, jamais utilisé pour ajuster quoi que ce soit.

`split_seed` (42) fixe les validations pour toutes les expériences. `fewshot_seed` choisit
les moteurs du budget ; à graine fixée, les tirages sont emboîtés (les 2 moteurs du budget
2 sont parmi les 5 du budget 5, etc.).

Utilisation : python pipeline_etapes/04_decoupage_par_moteur.py --source FD001 --cible FD002 --budget 5
"""

import _commun
from cmapss_tl import few_shot_units, load_subset, split_units

import pandas as pd

SPLIT_SEED = 42
VAL_FRACTION = 0.2


def main() -> None:
    args = _commun.parser(__doc__, budget=True).parse_args()

    _commun.titre(f"Étape 4 - Découpage par moteur ({args.source} -> {args.cible})")
    source = load_subset(args.source)
    src_train, src_val = split_units(source.train["unit"].unique(), VAL_FRACTION, SPLIT_SEED)
    print(f"Source {args.source} : {len(src_train)} moteurs train, {len(src_val)} moteurs validation")
    print(f"  validation : {src_val.tolist()}")

    cible = load_subset(args.cible)
    reservoir, tgt_val = split_units(cible.train["unit"].unique(), VAL_FRACTION, SPLIT_SEED)
    print(f"Cible {args.cible} : {len(tgt_val)} moteurs de validation fixes, "
          f"réservoir de {len(reservoir)} moteurs")

    n = len(reservoir) if args.budget is None else args.budget
    if isinstance(n, float):
        n = max(1, round(n * len(reservoir)))
    budget = few_shot_units(reservoir, n, args.graine_fewshot)
    print(f"Budget few-shot ({n} moteurs, graine {args.graine_fewshot}) : {budget.tolist()}")
    assert not set(src_train) & set(src_val) and not set(reservoir) & set(tgt_val)
    assert set(budget) <= set(reservoir)
    print("Aucun moteur n'apparaît dans deux jeux.")

    _commun.titre("Tirages emboîtés selon le budget et la graine")
    budgets = [b for b in (1, 2, 5, 10) if b <= len(reservoir)]
    table = pd.DataFrame(
        {f"graine {g}": [", ".join(map(str, few_shot_units(reservoir, b, g))) for b in budgets]
         for g in (0, 1)},
        index=pd.Index(budgets, name="moteurs cibles"),
    )
    _commun.afficher(table)


if __name__ == "__main__":
    main()
