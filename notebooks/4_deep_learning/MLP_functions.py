# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_error



"""                       Fonctions pour MLP                               """
# Ici on définit, avec une Classe, notre modèle MLP (nombre de couches, nombres de neuronnes par couche, taille entrée, taille sortie)



class MLP_Regressor(nn.Module):

  def __init__(self, input_size, hidden_size, output_size):
    super().__init__()
    layers = [] # Pour stocker les couches

    previous_size = input_size # Pour la première couche
    for size in hidden_size: # Créations des couches (initiale + intermédiaires)
            layers.append(nn.Linear(previous_size, size))
            layers.append(nn.ReLU())
            previous_size = size
    layers.append(nn.Linear(previous_size, output_size)) # Couche de sortie

    self.network = nn.Sequential(*layers)

  def forward(self, X):
    return self.network(X)


# Ici on définit une méthode de early stopping
class EarlyStopping:
    def __init__(self, patience=10, verbose=True, delta=0, path='best_mlp_model.pt'):
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.path = path
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                pass #print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            pass
            #print(f'Validation loss decreased ({self.val_loss_min:.4f} --> {val_loss:.4f}). Saving model ...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss
        
        

# ICI on définit dans une fonction, l'appel à l'entrainement du MLP 
def training_of_MLP(max_epochs, train_loader_MLP, val_loader_MLP, model, criterion, optimizer, device, early_stopping_MLP):
  train_loss_through_epochs = []
  val_loss_through_epochs = []

  for epoch in range(max_epochs):
    model.train()
    epoch_train_loss = 0
    for X_batch, y_batch in train_loader_MLP:
      X_batch = X_batch.to(device)
      y_batch = y_batch.to(device)
      optimizer.zero_grad()
      y_pred = model(X_batch)
      loss = criterion(y_pred, y_batch)
      loss.backward()
      optimizer.step()
      epoch_train_loss = epoch_train_loss + loss.item() * X_batch.size(0)

    # Calcul de la moyenne sur la taille du dataset
    epoch_train_loss = epoch_train_loss / len(train_loader_MLP.dataset)
    train_loss_through_epochs.append(epoch_train_loss)

    model.eval()
    epoch_valid_loss = 0
    with torch.no_grad():
        for X_val, y_val in val_loader_MLP:
          X_val = X_val.to(device)
          y_val = y_val.to(device)
          y_pred_val = model(X_val)
          loss_val = criterion(y_pred_val, y_val)
          epoch_valid_loss = epoch_valid_loss + loss_val.item() * X_val.size(0)

    epoch_valid_loss = epoch_valid_loss / len(val_loader_MLP.dataset)
    val_loss_through_epochs.append(epoch_valid_loss)

    #print(f"Epoch {epoch+1:02d}/{max_epochs} | Train RMSE: {np.sqrt(epoch_train_loss):.2f} | Val RMSE: {np.sqrt(epoch_valid_loss):.2f}")

    # Appel de l'Early Stopping passé en paramètre
    early_stopping_MLP(epoch_valid_loss, model)
    if early_stopping_MLP.early_stop:
      print("-> Early stopping déclenché à l'époch " + str(epoch))
      # Charger les meilleurs poids sauvegardés avant de retourner
      model.load_state_dict(torch.load(early_stopping_MLP.path))
      break
      
  print("Fin de l'entrainement.")

  return model, train_loss_through_epochs, val_loss_through_epochs







"""                     Pour évaluer un modèle sur un dataloader                            """
def evaluate_MLP(model, data_loader, device):
    model.eval()
    total_squared_error = 0

    with torch.no_grad():
        for X, y in data_loader:
            X = X.to(device)
            y = y.to(device)

            y_pred = model(X)
            total_squared_error += torch.sum((y_pred - y)**2).item()

    RMSE = np.sqrt(total_squared_error / len(data_loader.dataset))

    return RMSE







"""                     Ici on définit la fonction pour tracer les loss curves              """
def plot_loss_curves(train_loss, val_loss, start_epoch=3):
    """
    Affiche les courbes de perte (RMSE ou MSE) d'entraînement et de validation.
    """
    plt.figure(figsize=(10, 6))
    
    # On trace à partir de l'époque de départ demandée
    plt.plot(range(start_epoch, len(train_loss) + 1),
             [np.sqrt(l) for l in train_loss[start_epoch-1:]],
             label="Train RMSE", color="blue")

    plt.plot(range(start_epoch, len(val_loss) + 1),
             [np.sqrt(l) for l in val_loss[start_epoch-1:]],
             label="Validation RMSE", color="red")

    plt.xlabel("Epochs")
    plt.ylabel("Loss (RMSE)")
    plt.title("Training vs Validation Performance (RMSE)")
    plt.legend()
    plt.grid(True)
    plt.show()




"""                      Ici on définit la fonction pour faire le test ?                    """
def test_of_MLP(model, test_loader_MLP, criterion, device):
    """
    Évalue le MLP sur le jeu de test, calcule la MSE et la RMSE,
    et affiche les prédictions en fonction des vraies valeurs de RUL.
    """
    model.eval()
    test_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader_MLP:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)

            test_loss += loss.item() * X_batch.size(0)

            all_preds.extend(y_pred.cpu().numpy().flatten())
            all_targets.extend(y_batch.cpu().numpy().flatten())

    # Calcul des métriques
    test_loss = test_loss / len(test_loader_MLP.dataset)
    test_rmse = np.sqrt(test_loss)

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    test_mae = mean_absolute_error(all_targets, all_preds)

    print("========== RÉSULTATS DU TEST SUR LE MLP ==========")
    print(f"Test MSE  : {test_loss:.4f}")
    print(f"Test RMSE : {test_rmse:.4f} cycles")
    print(f"Test MAE  : {test_mae:.4f} cycles\n")

    # Scatter plot
    plt.figure(figsize=(8, 8))

    plt.scatter(all_targets, all_preds, alpha=0.6, edgecolors='black')

    # Droite y = x
    min_val = min(all_targets.min(), all_preds.min())
    max_val = max(all_targets.max(), all_preds.max())

    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        'k--',
        label='Prédiction parfaite (y = x)'
    )

    plt.xlabel("RUL réel (cycles)")
    plt.ylabel("RUL prédit (cycles)")
    plt.title("RUL prédit vs RUL réel")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    plt.show()

    return test_loss, test_rmse, all_preds, all_targets




"""                         Seed pour l'initialisation                                      """
import torch
import numpy as np
import random

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    torch.use_deterministic_algorithms(True)



