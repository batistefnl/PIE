"""Chargement des fichiers texte bruts de C-MAPSS, avec contrôles d'intégrité et RUL."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import EXPECTED_UNITS, RAW_COLS, SUBSETS

_PACKAGE_ROOT = Path(__file__).resolve().parent


def default_data_dir() -> Path:
    """Dossier ``data/`` du dépôt (contient ``train_data/`` et ``test_data/``)."""
    return _PACKAGE_ROOT.parent / "data"


def subset_files(subset: str, data_dir: str | Path | None = None) -> dict[str, Path]:
    """Chemins des trois fichiers d'un jeu."""
    _check_subset(subset)
    root = Path(data_dir) if data_dir is not None else default_data_dir()
    return {
        "train": root / "train_data" / f"train_{subset}.txt",
        "test": root / "test_data" / f"test_{subset}.txt",
        "rul": root / "test_data" / f"RUL_{subset}.txt",
    }


@dataclass(frozen=True)
class RawSubset:
    """Un jeu C-MAPSS tel que chargé depuis le disque.

    Les deux tableaux contiennent les 26 colonnes brutes plus ``RUL`` (durée de vie
    restante réelle, en cycles, non plafonnée), triés par ``(unit, cycle)``.
    """

    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    sha256: str  # empreinte des trois fichiers sources

    @property
    def n_train_units(self) -> int:
        return int(self.train["unit"].nunique())

    @property
    def n_test_units(self) -> int:
        return int(self.test["unit"].nunique())


def load_subset(subset: str, data_dir: str | Path | None = None) -> RawSubset:
    """Charge un jeu, le contrôle par rapport à la structure connue et ajoute la RUL.

    Les moteurs d'entraînement fonctionnent jusqu'à la panne, donc
    ``RUL = dernier_cycle - cycle``. Les moteurs de test s'arrêtent avant la panne ;
    ``RUL_FD00x.txt`` donne leur RUL après le dernier cycle observé, donc
    ``RUL = dernier_cycle + RUL_au_dernier_cycle - cycle``.
    """
    files = subset_files(subset, data_dir)
    for kind, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"Fichier {kind} introuvable pour {subset} : {path}. Passer data_dir= le dossier "
                "qui contient train_data/ et test_data/."
            )

    train = _read_table(files["train"])
    test = _read_table(files["test"])
    rul_end = pd.read_csv(files["rul"], sep=r"\s+", header=None).iloc[:, 0].to_numpy()

    _validate(subset, "train", train)
    _validate(subset, "test", test)
    if len(rul_end) != test["unit"].nunique():
        raise ValueError(
            f"{subset} : le fichier RUL a {len(rul_end)} lignes pour "
            f"{test['unit'].nunique()} moteurs de test."
        )

    last_train = train.groupby("unit")["cycle"].transform("max")
    train["RUL"] = (last_train - train["cycle"]).astype(np.int64)

    # Les moteurs de test sont numérotés de 1 à N, dans l'ordre des lignes du fichier RUL.
    last_test = test.groupby("unit")["cycle"].transform("max")
    rul_at_end = pd.Series(rul_end, index=np.arange(1, len(rul_end) + 1))
    test["RUL"] = (last_test + test["unit"].map(rul_at_end) - test["cycle"]).astype(np.int64)

    return RawSubset(name=subset, train=train, test=test, sha256=_fingerprint(files.values()))


def _read_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(RAW_COLS):
        raise ValueError(f"{path.name} : {len(RAW_COLS)} colonnes attendues, {df.shape[1]} trouvées.")
    df.columns = RAW_COLS
    df[["unit", "cycle"]] = df[["unit", "cycle"]].astype(np.int64)
    return df.sort_values(["unit", "cycle"], kind="stable").reset_index(drop=True)


def _validate(subset: str, kind: str, df: pd.DataFrame) -> None:
    expected = EXPECTED_UNITS[subset][kind]
    units = df["unit"].unique()
    if len(units) != expected or not np.array_equal(np.sort(units), np.arange(1, expected + 1)):
        raise ValueError(
            f"{subset} {kind} : moteurs 1 à {expected} attendus, {len(units)} moteurs trouvés."
        )
    if df.isna().any().any():
        raise ValueError(f"{subset} {kind} : le fichier contient des valeurs manquantes.")
    first = df.groupby("unit")["cycle"].min()
    steps = df.groupby("unit")["cycle"].diff().dropna()
    if (first != 1).any() or (steps != 1).any():
        raise ValueError(
            f"{subset} {kind} : les cycles de chaque moteur doivent valoir 1, 2, 3, ... sans trou."
        )


def _fingerprint(paths) -> str:
    # Les fins de ligne sont normalisées : une copie Windows (CRLF) et une copie Linux ou
    # Colab (LF) des mêmes données donnent la même empreinte.
    digest = hashlib.sha256()
    for path in paths:
        digest.update(Path(path).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def _check_subset(subset: str) -> None:
    if subset not in SUBSETS:
        raise ValueError(f"Jeu inconnu {subset!r} ; choisir parmi {SUBSETS}.")
