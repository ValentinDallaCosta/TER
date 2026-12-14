import torch 
from torch import nn
import numpy as np
import matplotlib.pyplot as plt
import gestion_donnees as gd


# RECUPERATION DES DONNEES
X_data, y_data, _ = gd.recover_data(1)
trainloader, testloader = gd.to_loader_unique(X_data, y_data)

INPUT_SIZE = X_data.shape[1] # Nb de descripteurs calculés : distance au barycentre, variation de surface, et les 3 composantes de la normale
HIDDEN_SIZE = 32
OUTPUT_SIZE = 1 # Valeur de l'étiquette de classification (0 ou 1, arrête ou pas)
NB_EPOQUES = 15


# CREATION DU MODELE DE RESEAU DE NEURONES
class ClassificationPoint(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
        )
    def forward(self, x):
        return self.linear(x)

def accuracy_fn(y_pred, y_true):
    correct = torch.eq(y_pred, y_true).sum().item()
    acc = (correct / len(y_true)) * 100
    return acc

def train_step(model : torch.nn.Module, loss_fn : torch.nn.Module, optimizer : torch.optim.Optimizer, dataLoader : torch.utils.data.DataLoader):
    model.train()
    train_loss, train_acc = 0, 0
    for X_train_batch, y_train_batch in dataLoader:
        y_pred_logits = model(X_train_batch)
        y_prediction = torch.sigmoid(y_pred_logits) >= 0.5

        loss = loss_fn(y_pred_logits, y_train_batch)
        train_loss += loss
        train_acc += accuracy_fn(y_true=y_train_batch,
                                 y_pred=y_prediction) # Go from logits -> pred labels

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    train_loss /= len(dataLoader)
    train_acc /= len(dataLoader)
    print(f"Train loss: {train_loss:.5f} | Train accuracy: {train_acc:.2f}%")

def test_step(model : torch.nn.Module, loss_fn : torch.nn.Module, dataLoader : torch.utils.data.DataLoader):
    model.eval()
    accuracy = []
    with torch.inference_mode():
        for X_test_batch, y_test_batch in dataLoader:
            test_predictions_logits = model(X_test_batch)
            test_predictions = torch.sigmoid(test_predictions_logits) >= 0.5
            test_loss = loss_fn(test_predictions_logits, y_test_batch)
            accuracy.append(accuracy_fn(test_predictions, y_test_batch))
        print(f"Test Loss: {test_loss.item()}, Test Accuracy: {np.mean(accuracy)}")
    
if __name__ == "__main__":
    # CREATION DU MODELE
    model_0 = ClassificationPoint(input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE, output_size= OUTPUT_SIZE)

    # FONCTION DE PERTE ET OPTIMIZATEUR
    loss_fn = nn.BCEWithLogitsLoss()  # Pour classification binaire
    optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.01) # Méthode de descente de gradiant

    # ENTRAINEMENT
    epoques = NB_EPOQUES
    for epoque in range(epoques):
        train_step(model_0, loss_fn, optimizer, trainloader)

        # TEST TOUTE LES 2 EPOQUES
        if epoque+1 % 2 == 0:
            print(f"Epoque {epoque} :\n")
            test_step(model_0, loss_fn, testloader)
            

    gd.save_model(model_0, "model_15_epoque")
