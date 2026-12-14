"""Réentraînement FD001 des cinq configurations retenues, sans nouvelle recherche."""
import argparse
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

DOSSIER = Path(__file__).resolve().parent
RACINE = DOSSIER.parent
sys.path.insert(0, str(RACINE))

from cmapss_tl import build_transfer_data
from cmapss_tl.torch_utils import predict, seed_everything
from modeles import lstm, mlp, tcn, transformer, xgb

MODELES = {m.__name__.split(".")[-1]: m for m in (tcn, lstm, transformer, mlp, xgb)}
GRAINES = (1, 2, 3)
EXPORTS = DOSSIER / "joblib"


def predire(nom, modele, fenetres, cap):
    if nom == "xgb":
        return modele.predict(xgb.aplatir(fenetres))
    return predict(modele, fenetres, target_scale=cap)


def entrainer(nom, data, threads):
    module = MODELES[nom]
    historique = RACINE / "results" / nom
    params = json.loads((historique / "FD001_params.json").read_text(encoding="utf-8"))
    ancien = pd.read_csv(historique / "FD001_resultats.csv")
    for cle in ("config_hash", "data_sha256"):
        if not ancien[cle].eq(data.run_info()[cle]).all():
            raise ValueError(f"{nom} : {cle} diffère du benchmark initial")
    for cle, valeur in params.items():
        np.testing.assert_allclose(ancien[f"hp_{cle}"], valeur, rtol=1e-10)
    src, cap = data.source, data.config.rul_cap
    paquet = dict(nom=nom, modele=module.NOM, params=params, config=data.config.to_dict(),
                  colonnes=data.feature_names, normaliseur=src.normalizer, unites=src.units,
                  data_sha256=data.data_sha256, modeles={}, entrainements={},
                  python=platform.python_version(), versions={p: version(p) for p in
                  ("torch", "xgboost", "numpy", "pandas", "joblib", "scikit-learn", "scipy", "matplotlib")})
    seed_everything(GRAINES[0])
    avant = {}
    for g in GRAINES:
        print(f"{module.NOM} | graine {g}", flush=True)
        if nom == "xgb":
            debut = time.perf_counter()
            model = xgb.creer(params, g).set_params(n_jobs=threads)
            model.fit(xgb.aplatir(src.train), src.train.y,
                      eval_set=[(xgb.aplatir(src.val), src.val.y)], verbose=False)
            duree = time.perf_counter() - debut
            info = dict(n_arbres=model.best_iteration + 1, duree_s=duree,
                        rmse_val=xgb.rmse_validation(model), calcul=f"cpu ({threads} threads)")
        else:
            e = module.Entrainement(module.nouveau_modele(data, params, g), params,
                                    src.train, src.val, cap, g)
            e.epoques(30, patience=7, verbose=True)
            model = e.meilleur_modele().cpu()
            info = dict(epoques=e.n_epoques, meilleure_epoque=e.meilleure_epoque, duree_s=e.duree_s,
                        n_parametres=sum(p.numel() for p in model.parameters() if p.requires_grad),
                        rmse_val=e.meilleur_rmse, calcul=f"{module.DEVICE} ({threads} threads)")
        print(info, flush=True)
        paquet["modeles"][g] = model
        paquet["entrainements"][g] = info
        avant[g] = predire(nom, model, src.test, cap)

    EXPORTS.mkdir(exist_ok=True)
    fichier = EXPORTS / f"FD001_{nom}.joblib"
    temporaire = fichier.with_suffix(".tmp")
    joblib.dump(paquet, temporaire, compress=3)
    recharge = joblib.load(temporaire)
    for g, model in recharge["modeles"].items():
        np.testing.assert_array_equal(predire(nom, model, src.test, cap), avant[g])
    temporaire.replace(fichier)
    print(f"{fichier.name} vérifié", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--modeles", nargs="+", choices=list(MODELES), default=list(MODELES))
    cli.add_argument("--threads", type=int, default=2)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    source = build_transfer_data(source="FD001")
    for nom in args.modeles:
        entrainer(nom, source, args.threads)
