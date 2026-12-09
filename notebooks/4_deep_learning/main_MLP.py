# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import copy
from sklearn.pipeline import Pipeline as SkPipeline
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn



from data_creation.data_functions import *
from data_creation.data_functions import add_RUL_to_test_dataset, split_train_val_by_unit, PandasStandardScaler, WindowFeatures, ConvertingWindowsToInputData
from data_creation.data_functions import get_last_windows_test, get_pytorch_dataloaders, display_pipeline_summary

from models.MLP.MLP_functions import *
from models.MLP.MLP_functions import MLP_Regressor, EarlyStopping, training_of_MLP, plot_loss_curves, test_of_MLP, set_seed


from models.MLP.treating_results_functions import *
from models.MLP.treating_results_functions import colormap_predictions, curve_predictions_RMSE





FD001_train = "data/train_data/train_FD001.txt"
FD001_test = "data/test_data/test_FD001.txt"
FD001_test_RUL = "datatest_data/RUL_FD001.txt"

index_names = ['unit', 'cycle']
setting_names = ['setting1', 'setting2', 'setting3']
sensor_names = ['m{}'.format(i+1) for i in range(0,21)]
col_names = index_names + setting_names + sensor_names

df_FD001_train = pd.read_csv(FD001_train, sep=r"\s+", header=None, names = col_names)
df_FD001_test = pd.read_csv(FD001_test, sep=r"\s+", header=None, names = col_names)
df_FD001_test_RUL = pd.read_csv(FD001_test_RUL, sep=r"\s+", header=None, names = ["RUL"])

# adding the RUL column
max_cycle_per_unit = df_FD001_train.groupby("unit")["cycle"].max() # Compute max cycle per engine
df_FD001_train["RUL"] = df_FD001_train["unit"].map(max_cycle_per_unit) - df_FD001_train["cycle"] # Compute RUL (vectorized version)


RUL_max = 125
df_FD001_train["RUL"] = df_FD001_train["RUL"].clip(upper=RUL_max)
#df_FD001_train = df_FD001_train[df_FD001_train["RUL"] <= RUL_max].copy()



"""         ---------------------LES PARAMETRES POUR LES DONNEES--------------------- """
random_seed_split_train_val = 42 # Laisser ce seed à 42
percentage_validation_from_train = 0.2
size_of_window = 30
statistics_to_compute = ["mean", "std", "q50"] 

# Pour données en Tensor (PyTorch):
BATCH_SIZE = 128


"""         ---------------------LES PARAMETRES POUR MLP---------------------         """
learning_rate_MLP = 0.0001
weight_decay_MLP = 0.001
hidden_size_MLP = [128, 128]
seed_MLP = 42








"""------------------------------------------------DATA PIPELINE HERE-------------------------------------------"""


""" ICI on fait le split entre jeu d'entrainement et jeu de validation """
# Définition des données pour l'entrainement (entrainement + validation) et des données pour le test
train = copy.deepcopy(df_FD001_train)
test = copy.deepcopy(df_FD001_test)
test_avec_RUL = add_RUL_to_test_dataset(test, df_FD001_test_RUL)

# Séparation des données d'entrainement en données d'entrainement et de validation
train_data, val_data = split_train_val_by_unit(train, val_size = percentage_validation_from_train, random_state=random_seed_split_train_val)
test_data = test_avec_RUL

test_data["RUL"] = test_data["RUL"].clip(upper=RUL_max)



""" ICI on obtient les données Numpy """
# Data pipeline (création des fenetres - avec notre PandasStandardScaler personnalisé défini dans la cellule suivante)
data_pipeline = SkPipeline([
    ('scaler', PandasStandardScaler()),
    ('window_features', WindowFeatures(window_size=size_of_window, stats_to_compute=statistics_to_compute, degree_polynom=1)),
    ('convert_to_xy', ConvertingWindowsToInputData())
    ])

# Comme le split pour train et valid data est fait en amont sur les engine data, alors id_engines_train et val,
X_windows_train, y_windows_train, id_engines_train = data_pipeline.fit_transform(train_data)
X_windows_val, y_windows_val, id_engines_val = data_pipeline.transform(val_data)
X_windows_test, y_windows_test, id_engines_test = data_pipeline.transform(test_data)

# Utilisation de la fonction avec les tableaux NumPy déjà générés par la pipeline
X_last_windows_test, y_last_windows_test, id_engines_last_windows_test = get_last_windows_test(X_windows_test, y_windows_test, id_engines_test)


""" ICI on obtient les données Tensor """
# Obtention des loaders directement via la fonction
train_loader, val_loader, test_loader, test_last_loader = get_pytorch_dataloaders(
    X_windows_train, y_windows_train,
    X_windows_val, y_windows_val,
    X_windows_test, y_windows_test,
    X_last_windows_test, y_last_windows_test,
    batch_size=BATCH_SIZE)


""" Ici on appelle la fonction affichage """
"""
display_pipeline_summary(
    X_windows_train, y_windows_train, id_engines_train,
    X_windows_val, y_windows_val, id_engines_val,
    X_windows_test, y_windows_test,
    X_last_windows_test, y_last_windows_test,
    size_of_window)
"""   




"""----------------------------------------------------MLP PIPELINE HERE----------------------------------------"""


"""                        On créé notre MLP                                 """
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
set_seed(seed_MLP)

input_size_data = X_windows_train.shape[1]
my_MLP = MLP_Regressor(input_size = input_size_data, hidden_size = hidden_size_MLP, output_size=1)
my_MLP = my_MLP.to(device)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(my_MLP.parameters(), lr=learning_rate_MLP, weight_decay = weight_decay_MLP)

# Pour entrainement :
max_epochs = 200
train_loss_through_epochs = []
val_loss_through_epochs = []


"""                         On entraine le modèle ici                        """
# Entraînement du modèle en appelant la fonction
early_stopping = EarlyStopping(patience=10, verbose=True, path='best_mlp_model.pt')

my_MLP, train_loss_through_epochs, val_loss_through_epochs = training_of_MLP(
    max_epochs=max_epochs,
    train_loader_MLP=train_loader,
    val_loader_MLP=val_loader,
    model=my_MLP,
    criterion=criterion,
    optimizer=optimizer,
    device=device, 
    early_stopping_MLP=early_stopping)


"""                         On dessine les loss curves                       """
plot_loss_curves(train_loss_through_epochs, val_loss_through_epochs, start_epoch=1)



"""                         On test notre MLP sur les données de test        """
test_loss, test_rmse, y_pred, y_target = test_of_MLP(
    model=my_MLP,
    test_loader_MLP=test_last_loader,
    criterion=criterion,
    device=device)



colormap_predictions(y_pred, y_target)
curve_predictions_RMSE(y_pred, y_target)