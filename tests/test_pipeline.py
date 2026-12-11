"""Tests de la pipeline de données cmapss_tl. À lancer depuis la racine du dépôt avec ``pytest``."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from cmapss_tl import (
    PipelineConfig,
    assign_conditions,
    build_transfer_data,
    default_data_dir,
    evaluate,
    few_shot_units,
    load_subset,
    make_windows,
    rmse,
    split_units,
)
from cmapss_tl.constants import EXPECTED_UNITS, SUBSETS
from cmapss_tl.io import _fingerprint


@pytest.fixture(scope="module")
def raw():
    return {s: load_subset(s) for s in SUBSETS}


# --------------------------------------------------------------------------- chargement

@pytest.mark.parametrize("subset", SUBSETS)
def test_chargement_nombres_et_rul(raw, subset):
    r = raw[subset]
    assert r.n_train_units == EXPECTED_UNITS[subset]["train"]
    assert r.n_test_units == EXPECTED_UNITS[subset]["test"]
    # Les moteurs d'entraînement tombent en panne à leur dernier cycle.
    assert (r.train.groupby("unit")["RUL"].min() == 0).all()
    # La RUL de test après le dernier cycle est celle du fichier officiel.
    rul_path = default_data_dir() / "test_data" / f"RUL_{subset}.txt"
    rul_file = pd.read_csv(rul_path, sep=r"\s+", header=None)[0].to_numpy()
    assert np.array_equal(r.test.groupby("unit")["RUL"].min().to_numpy(), rul_file)
    # La RUL diminue d'exactement un par cycle.
    for df in (r.train, r.test):
        assert (df.groupby("unit")["RUL"].diff().dropna() == -1).all()


def test_conditions_communes_aux_quatre_jeux(raw):
    for s in ("FD001", "FD003"):
        assert set(assign_conditions(raw[s].train)) == {0}
    for s in ("FD002", "FD004"):
        assert set(assign_conditions(raw[s].train)) == set(range(6))
        assert set(assign_conditions(raw[s].test)) == set(range(6))


def test_reglages_inconnus_rejetes():
    df = pd.DataFrame({"setting1": [5.0], "setting2": [0.5], "setting3": [80.0]})
    with pytest.raises(ValueError, match="condition C-MAPSS connue"):
        assign_conditions(df)


def test_empreinte_independante_des_fins_de_ligne(tmp_path):
    lf, crlf = tmp_path / "lf.txt", tmp_path / "crlf.txt"
    lf.write_bytes(b"1 2 3\n4 5 6\n")
    crlf.write_bytes(b"1 2 3\r\n4 5 6\r\n")
    assert _fingerprint([lf]) == _fingerprint([crlf])


# ----------------------------------------------------------------------------- fenêtres

def _toy(lengths, n_feat=2):
    rows = []
    for unit, length in enumerate(lengths, start=1):
        for c in range(1, length + 1):
            rows.append({"unit": unit, "cycle": c, "RUL": length - c + 10,
                         **{f"f{j}": 100 * unit + c + 0.1 * j for j in range(n_feat)}})
    return pd.DataFrame(rows), [f"f{j}" for j in range(n_feat)]


def test_fenetres_egales_aux_lignes_brutes():
    df, cols = _toy([8, 6])
    ws = make_windows(df, cols, window=4)
    assert ws.X.shape == (5 + 3, 4, 2)
    # Première fenêtre du moteur 1 = cycles 1 à 4 ; sa cible est la RUL au cycle 4.
    np.testing.assert_allclose(ws.X[0, :, 0], [101, 102, 103, 104])
    np.testing.assert_allclose(ws.X[0, :, 1], [101.1, 102.1, 103.1, 104.1], rtol=1e-6)
    assert ws.end_cycle[0] == 4 and ws.rul[0] == 8 - 4 + 10
    # La dernière fenêtre du moteur 2 finit à son dernier cycle.
    assert ws.unit[-1] == 2 and ws.end_cycle[-1] == 6
    np.testing.assert_allclose(ws.X[-1, :, 0], [203, 204, 205, 206])


def test_pas_aligne_sur_le_dernier_cycle():
    df, cols = _toy([10])
    ws = make_windows(df, cols, window=3, stride=4)
    # Fins aux cycles 10 et 6 (le cycle 2 est trop tôt pour une fenêtre de 3 cycles).
    assert list(ws.end_cycle) == [6, 10]


def test_plafond_applique_a_la_cible_seulement():
    df, cols = _toy([20])
    ws = make_windows(df, cols, window=5, rul_cap=12)
    assert ws.y.max() == 12
    assert ws.rul.max() == 20 - 5 + 10
    np.testing.assert_array_equal(ws.y, np.minimum(ws.rul, 12))


def test_completion_des_moteurs_courts():
    df, cols = _toy([3, 7])
    ws = make_windows(df, cols, window=5, last_only=True, pad="edge")
    assert len(ws) == 2 and list(ws.n_pad) == [2, 0]
    np.testing.assert_allclose(ws.X[0, :, 0], [101, 101, 101, 102, 103])
    assert ws.rul[0] == 10  # RUL au dernier cycle observé
    dropped = make_windows(df, cols, window=5, last_only=True, pad="drop")
    assert list(dropped.unit) == [2]
    # Les fenêtres glissantes ne sont jamais complétées : le moteur court ne fournit rien.
    assert list(np.unique(make_windows(df, cols, window=5).unit)) == [2]


@pytest.mark.parametrize("subset,n_short", [("FD001", 0), ("FD002", 6), ("FD003", 0), ("FD004", 11)])
def test_tous_les_moteurs_de_test_sont_evalues(subset, n_short):
    data = build_transfer_data(source=subset)
    test = data.source.test
    assert len(test) == EXPECTED_UNITS[subset]["test"]
    assert int((test.n_pad > 0).sum()) == n_short
    assert np.array_equal(test.unit, np.arange(1, len(test) + 1))
    dropped = build_transfer_data(source=subset, pad="drop").source.test
    assert len(dropped) == len(test) - n_short


# ---------------------------------------------------------------------------- découpages

def test_decoupage_identique_a_sklearn_et_aux_anciens_notebooks():
    from sklearn.model_selection import train_test_split

    units = np.arange(1, 101)
    tr, va = split_units(units, 0.2, seed=42)
    sk_tr, sk_va = train_test_split(units, test_size=0.2, random_state=42, shuffle=True)
    assert set(tr) == set(sk_tr) and set(va) == set(sk_va)


def test_tirages_few_shot_emboites_et_reproductibles():
    pool = np.arange(1, 201)
    picks = [set(few_shot_units(pool, n, seed=3)) for n in (1, 2, 5, 10, 50)]
    assert all(a <= b for a, b in zip(picks, picks[1:]))
    assert set(few_shot_units(pool, 10, seed=3)) != set(few_shot_units(pool, 10, seed=4))
    with pytest.raises(ValueError):
        few_shot_units(pool, 201, seed=0)


def test_aucun_moteur_dans_deux_jeux():
    data = build_transfer_data(source="FD003", target="FD002", target_n_train=10)
    s, t = data.source.units, data.target.units
    assert not set(s["train"]) & set(s["val"])
    assert sorted(s["train"] + s["val"]) == list(range(1, 101))
    assert not set(t["pool"]) & set(t["val"])
    assert sorted(t["pool"] + t["val"]) == list(range(1, 261))
    assert set(t["train"]) <= set(t["pool"]) and len(t["train"]) == 10
    for dom in data.domains():
        assert set(dom.train.units) == set(dom.units["train"])
        assert set(dom.val.units) == set(dom.units["val"])


def test_validation_cible_fixe_quels_que_soient_budget_et_graine():
    vals = {
        tuple(build_transfer_data(source="FD001", target="FD003", target_n_train=n,
                                  fewshot_seed=seed).target.units["val"])
        for n in (1, 5) for seed in (0, 1)
    }
    assert len(vals) == 1


# ------------------------------------------------------------------------- normalisation

def test_normaliseur_ajuste_sur_les_moteurs_d_entrainement(raw):
    data = build_transfer_data(source="FD002", normalization="condition")
    norm = data.source.normalizer
    train_rows = raw["FD002"].train[raw["FD002"].train["unit"].isin(data.source.units["train"])]
    cond = assign_conditions(train_rows)
    for c in range(6):
        expected = train_rows.loc[cond == c, data.feature_names].to_numpy().mean(axis=0)
        np.testing.assert_allclose(norm.mean_[c], expected, rtol=1e-10)


def test_normalisation_globale_identique_a_standard_scaler(raw):
    from sklearn.preprocessing import StandardScaler

    data = build_transfer_data(source="FD001", normalization="global", features="all24")
    train_rows = raw["FD001"].train[raw["FD001"].train["unit"].isin(data.source.units["train"])]
    cols = data.feature_names
    sk = StandardScaler().fit(train_rows[cols])
    np.testing.assert_allclose(data.source.normalizer.mean_[0], sk.mean_, rtol=1e-10)
    first = train_rows[train_rows["unit"] == data.source.units["train"][0]].iloc[:30]
    np.testing.assert_allclose(data.source.train.X[0], sk.transform(first[cols]), atol=1e-5)


def test_donnees_d_entrainement_centrees_reduites_par_condition():
    data = build_transfer_data(source="FD004", window=1, val_fraction=0.0, condition_onehot=True)
    rows = data.source.train.X[:, 0, :]  # window=1 : une ligne par cycle
    X, cond = rows[:, :24], rows[:, 24:].argmax(axis=1)
    for c in range(6):
        Xc = X[cond == c]
        np.testing.assert_allclose(Xc.mean(axis=0), 0.0, atol=1e-4)
        # Écart-type 1 dans chaque condition, sauf les colonnes constantes, ramenées à 0.
        std = Xc.std(axis=0)
        assert np.all(np.isclose(std, 1.0, atol=1e-3) | np.isclose(std, 0.0, atol=1e-6))
        assert np.isclose(std, 1.0, atol=1e-3).sum() >= 14


def test_options_des_statistiques_cibles():
    with pytest.raises(ValueError, match="données d'ajustement du normaliseur"):
        build_transfer_data(source="FD001", target="FD002", target_norm_stats="source")
    with pytest.raises(ValueError, match="au moins un moteur cible"):
        build_transfer_data(source="FD001", target="FD002", target_n_train=0)
    zero_shot = build_transfer_data(source="FD001", target="FD002", target_n_train=0,
                                    target_norm_stats="target_unlabeled")
    assert zero_shot.target.train is None and len(zero_shot.target.test) == 259
    # Mêmes conditions des deux côtés : les statistiques de la source sont acceptées.
    same = build_transfer_data(source="FD001", target="FD003", target_norm_stats="source")
    assert same.target.normalizer is same.source.normalizer


def test_condition_en_one_hot():
    data = build_transfer_data(source="FD002", condition_onehot=True)
    assert data.n_features == 24 + 6
    onehot = data.source.train.X[:, :, 24:]
    assert set(np.unique(onehot)) == {0.0, 1.0}
    np.testing.assert_array_equal(onehot.sum(axis=2), 1.0)


# ------------------------------------------------------------- configuration et exécutions

def test_construction_deterministe():
    a = build_transfer_data(source="FD002", target="FD004", target_n_train=3, fewshot_seed=7)
    b = build_transfer_data(source="FD002", target="FD004", target_n_train=3, fewshot_seed=7)
    for dom_a, dom_b in zip(a.domains(), b.domains()):
        for (name, wa), wb in zip(dom_a.splits().items(), dom_b.splits().values()):
            np.testing.assert_array_equal(wa.X, wb.X, err_msg=name)
            np.testing.assert_array_equal(wa.y, wb.y, err_msg=name)
    assert a.run_info() == b.run_info()


def test_budget_en_fraction_et_entier_numpy():
    data = build_transfer_data(source="FD001", target="FD002", target_n_train=0.1)
    pool = len(data.target.units["pool"])
    assert len(data.target.units["train"]) == round(0.1 * pool)
    assert build_transfer_data(source="FD001", target="FD003",
                               target_n_train=np.int64(4)).run_info()["n_target_engines"] == 4


def test_empreinte_de_configuration_limitee_aux_champs_utiles():
    base = PipelineConfig(source="FD001", target="FD002", target_n_train=5)
    assert base.hash() == PipelineConfig(source="FD001", target="FD002", target_n_train=5,
                                         data_dir="ailleurs").hash()
    assert base.hash() != PipelineConfig(source="FD001", target="FD002", target_n_train=6).hash()


@pytest.mark.parametrize("bad", [
    {"source": "FD005"},
    {"source": "FD001", "target": "FD001"},
    {"features": "sensors99"},
    {"features": "sensors14"},
    {"features": ["s2", "s2"]},
    {"features": ["T24"]},
    {"normalization": "minmax"},
    {"window": 0},
    {"val_fraction": 1.0},
    {"target_n_train": -1},
    {"target_n_train": 1.5},
    {"target_n_train": True},
    {"rul_cap": 0},
])
def test_configurations_invalides_rejetees(bad):
    with pytest.raises(ValueError):
        PipelineConfig(**bad)


# ------------------------------------------------------------------------------ métriques

def test_evaluation_plafonnee_et_brute():
    m = evaluate([100, 150], [100, 125], rul_cap=125)
    assert m["rmse_capped"] == 0.0
    assert math.isclose(m["rmse_raw"], rmse([100, 150], [100, 125]))
    assert m["n"] == 2 and m["mae_raw"] == 12.5
    assert set(m) == {"n", "rmse_capped", "mae_capped", "rmse_raw", "mae_raw"}
    with pytest.raises(ValueError):
        evaluate([1, 2], [1, np.nan])


# -------------------------------------------------------------------------------- PyTorch

def test_outils_torch():
    torch = pytest.importorskip("torch")
    from cmapss_tl.torch_utils import make_loader, predict, seed_everything

    seed_everything(0)
    data = build_transfer_data(source="FD001")
    loader = make_loader(data.source.train, batch_size=64, shuffle=True, seed=0, target_scale=125)
    xb, yb = next(iter(loader))
    assert xb.shape == (64, 30, 24) and yb.shape == (64,) and float(yb.max()) <= 1.0
    order_a = next(iter(make_loader(data.source.train, 64, shuffle=True, seed=1)))[1]
    order_b = next(iter(make_loader(data.source.train, 64, shuffle=True, seed=1)))[1]
    assert torch.equal(order_a, order_b)

    class Constant(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return torch.full((x.shape[0], 1), 0.5) + 0 * self.w

    model = Constant().train()
    preds = predict(model, data.source.test, target_scale=125, batch_size=7)
    assert preds.shape == (100,) and np.allclose(preds, 62.5)
    assert model.training
