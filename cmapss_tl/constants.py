"""Caractéristiques fixes du jeu de données NASA C-MAPSS (turboréacteurs).

Références
----------
Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for
aircraft engine run-to-failure simulation. *PHM 2008*.
"""

from __future__ import annotations

SUBSETS: tuple[str, ...] = ("FD001", "FD002", "FD003", "FD004")

INDEX_COLS: list[str] = ["unit", "cycle"]
SETTING_COLS: list[str] = ["setting1", "setting2", "setting3"]
SENSOR_COLS: list[str] = [f"s{i}" for i in range(1, 22)]
RAW_COLS: list[str] = INDEX_COLS + SETTING_COLS + SENSOR_COLS

# Description des capteurs (Saxena et al., 2008, tableau 2).
SENSOR_DESCRIPTIONS: dict[str, str] = {
    "s1": "T2 - température totale en entrée de soufflante",
    "s2": "T24 - température totale en sortie du compresseur BP",
    "s3": "T30 - température totale en sortie du compresseur HP",
    "s4": "T50 - température totale en sortie de la turbine BP",
    "s5": "P2 - pression en entrée de soufflante",
    "s6": "P15 - pression totale dans le canal secondaire",
    "s7": "P30 - pression totale en sortie du compresseur HP",
    "s8": "Nf - vitesse physique de la soufflante",
    "s9": "Nc - vitesse physique du corps HP",
    "s10": "epr - rapport de pression moteur (P50/P2)",
    "s11": "Ps30 - pression statique en sortie du compresseur HP",
    "s12": "phi - débit carburant / Ps30",
    "s13": "NRf - vitesse corrigée de la soufflante",
    "s14": "NRc - vitesse corrigée du corps HP",
    "s15": "BPR - taux de dilution",
    "s16": "farB - richesse carburant/air du brûleur",
    "s17": "htBleed - enthalpie de prélèvement",
    "s18": "Nf_dmd - vitesse de soufflante demandée",
    "s19": "PCNfR_dmd - vitesse corrigée de soufflante demandée",
    "s20": "W31 - débit de refroidissement turbine HP",
    "s21": "W32 - débit de refroidissement turbine BP",
}

# Les 14 capteurs qui varient de façon continue à condition de vol fixée, dans les quatre
# jeux. À condition fixée, s1, s5, s18 et s19 sont constants, et s6, s10 et s16 ne prennent
# qu'une poignée de valeurs discrètes (17 au plus, s6 dans FD003) : ils portent peu
# d'information exploitable sur la dégradation. C'est le jeu de variables utilisé par la
# plupart des travaux sur C-MAPSS (p. ex. Li et al., 2018 ; Zheng et al., 2017).
SENSORS_14: list[str] = [
    "s2", "s3", "s4", "s7", "s8", "s9", "s11",
    "s12", "s13", "s14", "s15", "s17", "s20", "s21",
]

FEATURE_SETS: dict[str, list[str]] = {
    "sensors14": SENSORS_14,
    "sensors21": SENSOR_COLS,
    "all24": SETTING_COLS + SENSOR_COLS,
}

# Les six conditions de vol simulées : (altitude [kft], nombre de Mach, angle de manette
# des gaz TRA). Ce sont les mêmes points physiques dans tous les jeux : FD001 et FD003 ne
# volent qu'en condition 0 (niveau de la mer) ; FD002 et FD004 passent par les six.
# Attribuer les conditions par rapport à ces centroïdes fixes (au lieu d'un k-means ajusté
# sur chaque jeu) donne des numéros de condition qui ont le même sens dans le domaine
# source et dans le domaine cible.
OPERATING_CONDITIONS: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.00, 100.0),
    (10.0, 0.25, 100.0),
    (20.0, 0.70, 100.0),
    (25.0, 0.62, 60.0),
    (35.0, 0.84, 100.0),
    (42.0, 0.84, 100.0),
)
N_CONDITIONS: int = len(OPERATING_CONDITIONS)

# Étendue de chaque réglage, pour rendre les trois réglages comparables dans la distance
# à un centroïde. Les réglages bruts restent à moins de 0,3 % de leur centroïde dans les
# quatre jeux : une distance supérieure à CONDITION_TOLERANCE signifie que les données ne
# viennent pas de C-MAPSS.
SETTING_SCALE: tuple[float, float, float] = (42.0, 0.84, 40.0)
CONDITION_TOLERANCE: float = 0.05

# Nombre de moteurs par fichier, vérifié au chargement. FD004 compte 249 moteurs
# d'entraînement et 248 de test (le readme officiel les inverse).
EXPECTED_UNITS: dict[str, dict[str, int]] = {
    "FD001": {"train": 100, "test": 100},
    "FD002": {"train": 260, "test": 259},
    "FD003": {"train": 100, "test": 100},
    "FD004": {"train": 249, "test": 248},
}

SUBSET_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "FD001": {"conditions": "1 (niveau de la mer)", "fault_modes": "HPC"},
    "FD002": {"conditions": "6", "fault_modes": "HPC"},
    "FD003": {"conditions": "1 (niveau de la mer)", "fault_modes": "HPC + soufflante"},
    "FD004": {"conditions": "6", "fault_modes": "HPC + soufflante"},
}

# Tous les couples ordonnés (source, cible) : les douze scénarios de transfert
# habituellement étudiés en adaptation de domaine sur C-MAPSS (p. ex. da Costa et al., 2020).
TRANSFER_SCENARIOS: list[tuple[str, str]] = [
    (s, t) for s in SUBSETS for t in SUBSETS if s != t
]
