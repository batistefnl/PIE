"""cmapss_tl : pipeline de données commune et testée pour le transfer learning sur NASA C-MAPSS.

Utilisation type dans un notebook de modèle ::

    from cmapss_tl import build_transfer_data, evaluate
    from cmapss_tl.torch_utils import make_loader, predict, seed_everything

    data = build_transfer_data(source="FD001", target="FD002", target_n_train=5)
    train_loader = make_loader(data.source.train, shuffle=True, seed=0, target_scale=125)
    ...
    metrics = evaluate(data.target.test.rul, predict(model, data.target.test, target_scale=125))

Les outils PyTorch sont dans :mod:`cmapss_tl.torch_utils`, pour que le reste du package
fonctionne sans PyTorch.
"""

from .constants import (
    FEATURE_SETS,
    OPERATING_CONDITIONS,
    SENSOR_DESCRIPTIONS,
    SENSORS_14,
    SUBSETS,
    TRANSFER_SCENARIOS,
)
from .io import default_data_dir, load_subset
from .metrics import evaluate, mae, nasa_score, rmse
from .pipeline import DomainData, PipelineConfig, TransferData, build_transfer_data
from .preprocessing import Normalizer, assign_conditions
from .splits import few_shot_units, split_units
from .windowing import WindowSet, make_windows

__version__ = "1.0.0"

__all__ = [
    "FEATURE_SETS",
    "OPERATING_CONDITIONS",
    "SENSOR_DESCRIPTIONS",
    "SENSORS_14",
    "SUBSETS",
    "TRANSFER_SCENARIOS",
    "DomainData",
    "Normalizer",
    "PipelineConfig",
    "TransferData",
    "WindowSet",
    "assign_conditions",
    "build_transfer_data",
    "default_data_dir",
    "evaluate",
    "few_shot_units",
    "load_subset",
    "mae",
    "make_windows",
    "nasa_score",
    "rmse",
    "split_units",
]
