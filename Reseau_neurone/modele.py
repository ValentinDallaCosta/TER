import torch 
from torch import nn
import numpy as np
from fonctions_calcul_descripteurs import compute_local_descriptors
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt



def generate_stepped_shape():
    positions = np.linspace(0, 4, 41)
    cell_centers = (positions[:-1] + positions[1:]) / 2
    x, y, z = np.meshgrid(cell_centers, cell_centers, cell_centers, indexing="ij")
    solid = np.zeros(x.shape, dtype=bool)

    boxes = [
        (0, 3, 0, 2, 0, 1),
        (1, 2, 2, 4, 0, 2),
        (3, 4, 0, 1, 0, 3),
        (2, 4, 1, 2, 1, 2),
    ]
    for x_min, x_max, y_min, y_max, z_min, z_max in boxes:
        solid |= (
            (x >= x_min) & (x < x_max)
            & (y >= y_min) & (y < y_max)
            & (z >= z_min) & (z < z_max)
        )

    surface_normals = {}
    for cell in np.argwhere(solid):
        cell = tuple(cell)
        for axis in range(3):
            other_axes = [dimension for dimension in range(3) if dimension != axis]
            for direction in (-1, 1):
                neighbor = list(cell)
                neighbor[axis] += direction
                if (
                    all(0 <= neighbor[d] < solid.shape[d] for d in range(3))
                    and solid[tuple(neighbor)]
                ):
                    continue

                face_coordinate = list(cell)
                face_coordinate[axis] += direction > 0
                for first_offset in (0, 1):
                    for second_offset in (0, 1):
                        vertex = face_coordinate.copy()
                        vertex[other_axes[0]] += first_offset
                        vertex[other_axes[1]] += second_offset
                        surface_normals.setdefault(tuple(vertex), set()).add(axis)

    point_indices = sorted(surface_normals)
    points = positions[np.asarray(point_indices)]
    edge_labels = np.array([
        len(surface_normals[index]) >= 2 for index in point_indices
    ], dtype=int).reshape(-1, 1)
    return points, edge_labels


X_data_start, y_data = generate_stepped_shape()
plt.figure(figsize=(8, 8))
ax = plt.subplot(111, projection='3d')
# Nuage de points
ax.scatter(X_data_start[:, 0], X_data_start[:, 1], X_data_start[:, 2], c=y_data.flatten(), cmap='coolwarm', s=50, label='Points')
ax.set_title('Nuage de points')
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.legend()
plt.show()

X_data = compute_local_descriptors(X_data_start, nb_voisins=15)
# On normalise tout :
X_data = StandardScaler().fit_transform(X_data)

# representation graphique en 3D du nuage de points et des normales



INPUT_SIZE = 5 # Pour les 5 descripteurs calculés : distance au barycentre, variation de surface, et les 3 composantes de la normale
HIDDEN_SIZE = 32
OUTPUT_SIZE = 1 # Valeur de l'étiquette de classification (0 ou 1, arrête ou pas)
NB_EPOQUES = 5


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

# CREATION DU MODELE
model_0 = ClassificationPoint(input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE, output_size= OUTPUT_SIZE)

# CREATION DU DATASET ET DES DATALOADERS
X_data = torch.from_numpy(X_data).type(torch.float)
y_data = torch.from_numpy(y_data).type(torch.float)
X_train, X_test, y_train, y_test = train_test_split(X_data, y_data, test_size=0.2, random_state=42)
train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

trainloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
testloader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# FONCTION DE PERTE ET OPTIMIZATEUR
loss_fn = nn.BCEWithLogitsLoss()  # Pour classification binaire
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.01) # Méthode de descente de gradiant
def accuracy_fn(y_pred, y_true):
    correct = torch.eq(y_pred, y_true).sum().item()
    acc = (correct / len(y_true)) * 100
    return acc


# ENTRAINEMENT
epoques = NB_EPOQUES
for epoque in range(epoques):
    model_0.train()
    for X_train_batch, y_train_batch in trainloader:
        predictions_logits = model_0(X_train_batch)

        loss = loss_fn(predictions_logits, y_train_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # TEST TOUTE LES 2 EPOQUES
    if epoque % 2 == 0:
        model_0.eval()
        accuracy = []
        with torch.inference_mode():
            for X_test_batch, y_test_batch in testloader:
                test_predictions_logits = model_0(X_test_batch)
                test_predictions = torch.sigmoid(test_predictions_logits) >= 0.5
                test_loss = loss_fn(test_predictions_logits, y_test_batch)
                accuracy.append(accuracy_fn(test_predictions, y_test_batch))
            print(f"Époque {epoque}: Test Loss: {test_loss.item()}, Test Accuracy: {np.mean(accuracy)}")

with torch.inference_mode():
    test_glob = torch.sigmoid(model_0(X_data)) >= 0.5


plt.figure(figsize=(8, 8))
ax = plt.subplot(111, projection='3d')
# Nuage de points
ax.scatter(X_data_start[:, 0], X_data_start[:, 1], X_data_start[:, 2], c=test_glob.flatten(), cmap='coolwarm', s=50, label='Points')
# Normales
ax.set_title('Nuage de points')
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.legend()
plt.show()