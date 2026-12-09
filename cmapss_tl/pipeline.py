"""Pipeline de données complète pour les expériences mono-domaine et de transfert sur C-MAPSS.

Un appel à :func:`build_transfer_data` renvoie tous les tableaux dont une expérience du
benchmark a besoin, construits de la même façon pour tous les modèles :

1. charger les jeux source et cible et les contrôler (:mod:`cmapss_tl.io`) ;
2. associer chaque cycle à sa condition de vol (centroïdes fixes, aucun ajustement) ;
3. découper par moteur : source -> train / val ; cible -> val / réservoir, puis tirer
   dans le réservoir les moteurs d'entraînement du budget few-shot ;
4. ajuster le normaliseur sur les moteurs d'entraînement uniquement, puis l'appliquer
   aux jeux train, val et test ;
5. découper en fenêtres, plafonner la cible d'entraînement et garder une dernière
   fenêtre par moteur de test.
"""

from __future__ import annotations

import hashlib
import json
import numbers
from dataclasses import asdict, dataclass, field, replace
from typing import Literal

import numpy as np
import pandas as pd

from .constants import FEATURE_SETS, N_CONDITIONS, SENSOR_COLS, SETTING_COLS, SUBSETS
from .io import RawSubset, load_subset
from .preprocessing import NormalizationMode, Normalizer, assign_conditions
from .splits import few_shot_units, split_units
from .windowing import PadMode, WindowSet, make_windows

TargetNormStats = Literal["target", "target_unlabeled", "source"]

CONDITION_COLS: list[str] = [f"cond{i}" for i in range(N_CONDITIONS)]

_ROLE_LABELS = {"source": "source", "target": "cible"}


@dataclass(frozen=True)
class PipelineConfig:
    """Tous les choix qui influent sur les données. Enregistrer ``config.to_dict()`` avec les résultats.

    Domaines
        ``source`` : jeu sur lequel le modèle est (pré-)entraîné. ``target`` : jeu vers
        lequel il est transféré, ou ``None`` pour une expérience mono-domaine.

    Variables
        ``features`` : ``"all24"`` (par défaut : les 3 réglages et les 21 capteurs, aucune
        colonne supprimée), ``"sensors21"`` (les 21 capteurs, sans les réglages) ou un tuple
        explicite de noms de colonnes. ``condition_onehot`` : ajouter 6 colonnes one-hot donnant la
        condition de vol.

    Normalisation
        ``normalization`` : ``"condition"`` (z-score par condition de vol, par défaut),
        ``"global"`` ou ``"none"``. Les statistiques de la source viennent toujours des
        moteurs d'entraînement source. ``target_norm_stats`` indique d'où viennent celles
        de la cible :

        * ``"target"`` (par défaut) : les seuls moteurs cibles du budget few-shot. Aucune
          donnée au-delà du budget étiqueté n'est utilisée.
        * ``"target_unlabeled"`` : tous les moteurs cibles du réservoir, sans leurs
          étiquettes. C'est l'hypothèse de l'adaptation de domaine non supervisée (les
          données cibles non étiquetées sont disponibles) ; c'est la seule option pour un
          transfert zero-shot vers une condition jamais vue.
        * ``"source"`` : les statistiques de la source. Échoue avec ``"condition"`` si la
          cible a des conditions que la source ne visite jamais (FD001/FD003 -> FD002/FD004).

    Fenêtres et cible
        ``window`` : cycles par fenêtre (30 : le plus court moteur de test de FD001 a
        31 cycles). ``train_stride`` : pas entre fenêtres d'entraînement. ``pad`` :
        ``"edge"`` complète les moteurs de test plus courts que ``window`` (6 dans FD002,
        11 dans FD004) pour qu'ils soient tous évalués ; ``"drop"`` les retire, ce qui
        biaise le jeu de test. ``rul_cap`` : plafond de la cible linéaire par morceaux
        (125 est le standard C-MAPSS ; ``None`` pour aucun plafond).

    Découpages
        ``val_fraction`` : part des moteurs d'entraînement source mis de côté pour la
        validation. ``target_val_fraction`` : part des moteurs d'entraînement cibles mis de
        côté comme validation cible fixe, disjointe du réservoir few-shot ; 0 pour aucune
        (fine-tuner alors pendant un nombre d'époques fixé). ``target_n_train`` : budget
        few-shot, en nombre de moteurs (``0`` pour du zero-shot), en fraction du réservoir
        dans (0, 1), ou ``None`` pour tout le réservoir. ``split_seed`` fixe les découpages
        de validation pour toutes les expériences ; ``fewshot_seed`` choisit les moteurs du
        réservoir qui forment le budget (la faire varier pour donner moyenne et dispersion
        sur les tirages).

    Divers
        ``include_test_windows`` : construire aussi toutes les fenêtres glissantes des
        moteurs de test (pour tracer des trajectoires de RUL). ``data_dir`` : dossier qui
        contient ``train_data/`` et ``test_data/`` (par défaut, le ``data/`` du dépôt).
    """

    source: str = "FD001"
    target: str | None = None
    features: str | tuple[str, ...] = "all24"
    condition_onehot: bool = False
    normalization: NormalizationMode = "condition"
    target_norm_stats: TargetNormStats = "target"
    window: int = 30
    train_stride: int = 1
    pad: PadMode = "edge"
    rul_cap: float | None = 125.0
    val_fraction: float = 0.2
    target_val_fraction: float = 0.2
    target_n_train: int | float | None = None
    split_seed: int = 42
    fewshot_seed: int = 0
    include_test_windows: bool = False
    data_dir: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.features, str):
            object.__setattr__(self, "features", tuple(self.features))
        if self.data_dir is not None:
            object.__setattr__(self, "data_dir", str(self.data_dir))
        n = self.target_n_train  # scalaires NumPy -> nombres Python, pour pouvoir sérialiser
        if isinstance(n, numbers.Integral) and not isinstance(n, bool):
            object.__setattr__(self, "target_n_train", int(n))
        elif isinstance(n, numbers.Real) and not isinstance(n, bool):
            object.__setattr__(self, "target_n_train", float(n))
        _validate_config(self)

    @property
    def feature_columns(self) -> list[str]:
        """Colonnes brutes utilisées en entrée, avant les éventuelles colonnes one-hot."""
        if isinstance(self.features, str):
            return list(FEATURE_SETS[self.features])
        return list(self.features)

    def to_dict(self) -> dict:
        d = asdict(self)
        if isinstance(d["features"], tuple):
            d["features"] = list(d["features"])
        return d

    def hash(self) -> str:
        """Empreinte courte de tous les champs qui influent sur les tableaux (sauf ``data_dir``)."""
        d = self.to_dict()
        d.pop("data_dir")
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


@dataclass
class DomainData:
    """Fenêtres d'un domaine.

    ``train`` et ``val`` contiennent toutes les fenêtres glissantes de leurs moteurs ;
    ``test`` contient une fenêtre par moteur de test, qui se termine à son dernier cycle
    observé (protocole officiel).
    """

    name: str
    role: Literal["source", "target"]
    train: WindowSet | None
    val: WindowSet | None
    test: WindowSet
    test_windows: WindowSet | None
    normalizer: Normalizer
    normalizer_fitted_on: str
    units: dict[str, list[int]] = field(default_factory=dict)

    def splits(self) -> dict[str, WindowSet]:
        named = {"train": self.train, "val": self.val, "test": self.test,
                 "test_windows": self.test_windows}
        return {k: v for k, v in named.items() if v is not None}


@dataclass
class TransferData:
    """Sortie de :func:`build_transfer_data`."""

    config: PipelineConfig
    feature_names: list[str]
    source: DomainData
    target: DomainData | None
    data_sha256: str

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    @property
    def window(self) -> int:
        return self.config.window

    @property
    def scenario(self) -> str:
        c = self.config
        return c.source if c.target is None else f"{c.source}->{c.target}"

    def domains(self) -> list[DomainData]:
        return [d for d in (self.source, self.target) if d is not None]

    def summary(self) -> pd.DataFrame:
        """Une ligne par jeu : moteurs, fenêtres, forme du tableau et étendue de la cible."""
        rows = []
        for dom in self.domains():
            for split, ws in dom.splits().items():
                rows.append({
                    "domaine": f"{_ROLE_LABELS[dom.role]} ({dom.name})",
                    "jeu": split,
                    "moteurs": ws.n_units,
                    "fenêtres": len(ws),
                    "forme de X": tuple(ws.X.shape),
                    "fenêtres complétées": int((ws.n_pad > 0).sum()),
                    "cible y min": float(ws.y.min()) if len(ws) else np.nan,
                    "cible y max": float(ws.y.max()) if len(ws) else np.nan,
                    "RUL réelle max": float(ws.rul.max()) if len(ws) else np.nan,
                })
        return pd.DataFrame(rows)

    def run_info(self) -> dict:
        """Identifiants à stocker avec chaque résultat, pour pouvoir remonter à son origine."""
        c = self.config
        n_target = len(self.target.units["train"]) if self.target is not None else None
        return {
            "scenario": self.scenario,
            "source": c.source,
            "target": c.target,
            "n_target_engines": n_target,
            "fewshot_seed": c.fewshot_seed if c.target is not None else None,
            "split_seed": c.split_seed,
            "config_hash": c.hash(),
            "data_sha256": self.data_sha256[:12],
        }

    def split_units(self) -> dict[str, dict[str, list[int]]]:
        """Numéros des moteurs de chaque jeu, p. ex. à archiver avec les annexes d'un article."""
        return {f"{d.role}:{d.name}": d.units for d in self.domains()}


def build_transfer_data(config: PipelineConfig | None = None, **overrides) -> TransferData:
    """Construit les fenêtres d'une expérience mono-domaine ou de transfert.

    Exemples
    --------
    >>> data = build_transfer_data(source="FD001")                       # mono-domaine
    >>> data = build_transfer_data(source="FD001", target="FD002",
    ...                            target_n_train=5, fewshot_seed=0)     # transfert, 5 moteurs
    >>> data.source.train.X.shape   # (N, window, n_variables)
    """
    cfg = replace(config, **overrides) if config is not None else PipelineConfig(**overrides)
    raw_cols = cfg.feature_columns
    feature_names = raw_cols + (CONDITION_COLS if cfg.condition_onehot else [])

    src_raw = _with_conditions(load_subset(cfg.source, cfg.data_dir))
    src_train_units, src_val_units = split_units(
        src_raw.train["unit"].unique(), cfg.val_fraction, cfg.split_seed
    )
    src_norm = Normalizer(cfg.normalization, raw_cols).fit(_rows(src_raw.train, src_train_units))
    source = _build_domain(
        src_raw, "source", cfg, src_train_units, src_val_units, src_norm,
        "moteurs d'entraînement source", feature_names,
    )

    target = None
    hashes = [src_raw.sha256]
    if cfg.target is not None:
        tgt_raw = _with_conditions(load_subset(cfg.target, cfg.data_dir))
        hashes.append(tgt_raw.sha256)
        pool, tgt_val_units = split_units(
            tgt_raw.train["unit"].unique(), cfg.target_val_fraction, cfg.split_seed
        )
        n = _resolve_budget(cfg.target_n_train, len(pool))
        tgt_train_units = few_shot_units(pool, n, cfg.fewshot_seed)
        tgt_norm, fitted_on = _target_normalizer(cfg, raw_cols, tgt_raw, tgt_train_units, pool, src_norm)
        target = _build_domain(
            tgt_raw, "target", cfg, tgt_train_units, tgt_val_units, tgt_norm,
            fitted_on, feature_names, pool=pool,
        )

    data_sha = hashlib.sha256("".join(hashes).encode()).hexdigest()
    return TransferData(cfg, feature_names, source, target, data_sha)


# --------------------------------------------------------------------------------------
# Fonctions internes
# --------------------------------------------------------------------------------------

def _with_conditions(raw: RawSubset) -> RawSubset:
    train, test = raw.train.copy(), raw.test.copy()
    train["condition"] = assign_conditions(train)
    test["condition"] = assign_conditions(test)
    return RawSubset(raw.name, train, test, raw.sha256)


def _rows(df: pd.DataFrame, units) -> pd.DataFrame:
    return df[df["unit"].isin(np.asarray(units))]


def _resolve_budget(n: int | float | None, pool_size: int) -> int:
    if n is None:
        return pool_size
    if not isinstance(n, numbers.Integral):  # fraction du réservoir
        return max(1, round(float(n) * pool_size))
    n = int(n)
    if n > pool_size:
        raise ValueError(
            f"target_n_train={n} dépasse les {pool_size} moteurs du réservoir cible."
        )
    return n


def _target_normalizer(cfg, raw_cols, tgt_raw, train_units, pool, src_norm):
    if cfg.normalization == "none":
        return Normalizer("none", raw_cols), "non normalisé"
    if cfg.target_norm_stats == "source":
        return src_norm, "moteurs d'entraînement source"
    if cfg.target_norm_stats == "target":
        if len(train_units) == 0:
            raise ValueError(
                "target_norm_stats='target' demande au moins un moteur cible d'entraînement. "
                "Pour un transfert zero-shot, utiliser 'target_unlabeled' ou 'source'."
            )
        rows = _rows(tgt_raw.train, train_units)
        label = f"{len(train_units)} moteurs cibles du budget few-shot"
    else:  # "target_unlabeled"
        rows = _rows(tgt_raw.train, pool)
        label = f"{len(pool)} moteurs cibles du réservoir, sans étiquettes"
    return Normalizer(cfg.normalization, raw_cols).fit(rows), label


def _build_domain(raw, role, cfg, train_units, val_units, normalizer, fitted_on,
                  feature_names, pool=None) -> DomainData:
    def prepare(df: pd.DataFrame) -> pd.DataFrame:
        out = normalizer.transform(df)
        if cfg.condition_onehot:
            onehot = np.eye(N_CONDITIONS, dtype=np.float32)[out["condition"].to_numpy()]
            out[CONDITION_COLS] = onehot
        return out

    def windows(units, split):
        if len(units) == 0:
            return None
        return make_windows(
            prepare(_rows(raw.train, units)), feature_names, cfg.window,
            stride=cfg.train_stride, rul_cap=cfg.rul_cap, domain=raw.name, split=split,
        )

    test_df = prepare(raw.test)
    test = make_windows(
        test_df, feature_names, cfg.window, last_only=True, pad=cfg.pad,
        rul_cap=cfg.rul_cap, domain=raw.name, split="test",
    )
    test_windows = None
    if cfg.include_test_windows:
        test_windows = make_windows(
            test_df, feature_names, cfg.window, rul_cap=cfg.rul_cap,
            domain=raw.name, split="test_windows",
        )

    units = {"train": _ints(train_units), "val": _ints(val_units)}
    if pool is not None:
        units["pool"] = _ints(pool)
    return DomainData(
        name=raw.name, role=role, train=windows(train_units, "train"),
        val=windows(val_units, "val"), test=test, test_windows=test_windows,
        normalizer=normalizer, normalizer_fitted_on=fitted_on, units=units,
    )


def _ints(units) -> list[int]:
    return [int(u) for u in np.asarray(units)]


def _validate_config(c: PipelineConfig) -> None:
    if c.source not in SUBSETS:
        raise ValueError(f"source doit être parmi {SUBSETS}, reçu {c.source!r}.")
    if c.target is not None and c.target not in SUBSETS:
        raise ValueError(f"target doit être parmi {SUBSETS} ou None, reçu {c.target!r}.")
    if c.target == c.source:
        raise ValueError("target doit différer de source (target=None pour un seul domaine).")
    if isinstance(c.features, str):
        if c.features not in FEATURE_SETS:
            raise ValueError(
                f"features doit être parmi {list(FEATURE_SETS)} ou une liste de colonnes."
            )
    else:
        allowed = set(SETTING_COLS + SENSOR_COLS)
        bad = [f for f in c.features if f not in allowed]
        if not c.features or bad or len(set(c.features)) != len(c.features):
            raise ValueError(f"Liste de variables invalide {list(c.features)} (inconnues : {bad}).")
    if c.normalization not in ("condition", "global", "none"):
        raise ValueError(f"normalization inconnue {c.normalization!r}.")
    if c.target_norm_stats not in ("target", "target_unlabeled", "source"):
        raise ValueError(f"target_norm_stats inconnu {c.target_norm_stats!r}.")
    if c.pad not in ("edge", "drop"):
        raise ValueError(f"pad inconnu {c.pad!r}.")
    if c.window < 1 or c.train_stride < 1:
        raise ValueError("window et train_stride doivent être >= 1.")
    if c.rul_cap is not None and c.rul_cap <= 0:
        raise ValueError("rul_cap doit être positif ou None.")
    for name in ("val_fraction", "target_val_fraction"):
        if not 0.0 <= getattr(c, name) < 1.0:
            raise ValueError(f"{name} doit être dans [0, 1).")
    n = c.target_n_train
    if isinstance(n, bool) or not (n is None or isinstance(n, numbers.Real)):
        raise ValueError("target_n_train doit être un entier, un réel dans (0, 1) ou None.")
    if isinstance(n, numbers.Integral):
        if n < 0:
            raise ValueError("target_n_train doit être >= 0.")
    elif n is not None and not 0.0 < n < 1.0:
        raise ValueError("Un target_n_train fractionnaire doit être dans (0, 1).")
