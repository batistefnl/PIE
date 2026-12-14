"""Recharge les modèles FD001, calcule les prédictions et les scores sans entraînement."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score

from entrainer import DOSSIER, EXPORTS, GRAINES, MODELES, predire
from cmapss_tl import PipelineConfig, build_transfer_data, evaluate
from cmapss_tl.constants import EXPECTED_UNITS

RESULTATS = DOSSIER / "resultats"
# Le contrôle FD003 permet également de figer le normaliseur FD001.
JEUX = ("FD001", "FD002", "FD003", "FD004", "FD003_stats_FD001")


def verifier_export(paquet, source):
    if (paquet["config"] != source.config.to_dict() or paquet["data_sha256"] != source.data_sha256
            or paquet["unites"] != source.source.units or paquet["colonnes"] != source.feature_names
            or tuple(paquet["modeles"]) != GRAINES):
        raise ValueError(f"Export incompatible avec FD001 : {paquet['modele']}")
    for attr in ("mean_", "std_", "counts_"):
        np.testing.assert_array_equal(getattr(paquet["normaliseur"], attr),
                                      getattr(source.source.normalizer, attr))


def charger(source):
    paquets, manifeste = {}, {}
    for nom, module in MODELES.items():
        fichier = EXPORTS / f"FD001_{nom}.joblib"
        p = joblib.load(fichier)
        verifier_export(p, source)
        if p["nom"] != nom or p["modele"] != module.NOM:
            raise ValueError(f"Modèle inattendu dans {fichier}")
        paquets[nom] = p
        manifeste[fichier.name] = {k: p[k] for k in (
            "modele", "params", "entrainements", "versions", "python", "data_sha256")}
        manifeste[fichier.name]["sha256"] = hashlib.sha256(fichier.read_bytes()).hexdigest()
    ecrire_json(RESULTATS / "exports.json", manifeste)
    return paquets


def ecrire_json(chemin, objet):
    chemin.write_text(json.dumps(objet, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")


def preparer(jeu, source):
    if jeu == "FD001":
        return source, source.source
    stats = "source" if jeu.endswith("_stats_FD001") else "target_unlabeled"
    data = build_transfer_data(source.config, target=jeu[:5], target_n_train=0,
                               target_norm_stats=stats)
    cible = data.target
    if cible.train is not None or cible.units["train"] or set(cible.units["pool"]) & set(cible.units["val"]):
        raise ValueError("Découpage cible incompatible avec le protocole zero-shot")
    return data, cible


def evaluer_jeu(jeu, data, domaine, paquets):
    test, cap = domaine.test, data.config.rul_cap
    n = EXPECTED_UNITS[domaine.name]["test"]
    np.testing.assert_array_equal(test.unit, np.arange(1, n + 1))
    if test.X.shape != (n, 30, 24) or data.config.feature_columns != data.feature_names:
        raise ValueError("Fenêtres incompatibles avec les modèles FD001")
    dossier = RESULTATS / jeu
    dossier.mkdir(exist_ok=True)
    norm = domaine.normalizer
    ecrire_json(dossier / "pipeline.json", {
        "config": data.config.to_dict(), "colonnes": data.feature_names, "decoupage": data.split_units(),
        "sha256_donnees": data.data_sha256, "normalisation": domaine.normalizer_fitted_on,
        "stats_par_condition": {i: {"cycles": int(norm.counts_[i]), "moyenne": norm.mean_[i].tolist(),
                                     "echelle": norm.std_[i].tolist()} for i in norm.fitted_conditions},
        "moteurs_test": n, "fenetres_completees": int((test.n_pad > 0).sum()),
        "moteurs_critiques": int((test.rul <= 50).sum()),
    })
    lignes, predictions = [], []
    for nom, p in paquets.items():
        for g, model in p["modeles"].items():
            pred = predire(nom, model, test, cap).astype(np.float64)
            identite = dict(modele=p["modele"], graine=g, evalue_sur=domaine.name,
                            bras="source" if jeu == "FD001" else "zero-shot",
                            scenario=data.scenario, stats="source" if jeu == "FD001" else data.config.target_norm_stats)
            lignes.append({
                **data.run_info(), **identite, "variables": data.config.features,
                **p["entrainements"][g], **{f"hp_{k}": v for k, v in p["params"].items()},
                **evaluate(test.rul, pred, cap),
                "r2_capped": r2_score(np.minimum(test.rul, cap), pred),
                "r2_raw": r2_score(test.rul, pred),
            })
            predictions.append(pd.DataFrame({
                **identite, "moteur": test.unit, "dernier_cycle": test.end_cycle, "padding": test.n_pad,
                "rul_reelle": test.rul, "rul_plafonnee": np.minimum(test.rul, cap), "rul_predite": pred,
            }))
    r = pd.DataFrame(lignes)
    r.to_csv(dossier / "resultats.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(dossier / "predictions.csv", index=False)
    print(jeu, domaine.normalizer_fitted_on, n, "moteurs de test")
    print(r.groupby("modele")[["rmse_capped", "mae_capped", "r2_capped"]].mean().sort_values("rmse_capped"))


def main():
    torch.set_num_threads(2)
    RESULTATS.mkdir(exist_ok=True)
    source = build_transfer_data(PipelineConfig(source="FD001"))
    paquets = charger(source)
    for jeu in JEUX:
        data, domaine = preparer(jeu, source)
        evaluer_jeu(jeu, data, domaine, paquets)


if __name__ == "__main__":
    main()
