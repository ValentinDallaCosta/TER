import torch
from torch import nn
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from fonctions_calcul_descripteurs import compute_local_descriptors

def recover_data(arg_data):
    """ arg_data est l'indice du fichier de l'image souhaité """
    name = "data_"+str(arg_data)+".ply"
    data_path = Path("Donnees")
    data_file = data_path / name

    # On récupère les coordonnées des points et les étiquettes
    with open(data_file, 'r') as f:
        lines = f.readlines()
        lines = lines[11:] # On ignore les 11 premières lignes de l'en-tête du fichier PLY

        # On récupère les coordonnées des points (3 premiers floats de chaque ligne)
        points = np.array([list(map(float, line.split()[:3])) for line in lines])

        # On récupère les couleurs des étiquettes (3 dernières valeurs de chaque ligne)
        labels = np.array([list(map(int, line.split()[3:])) for line in lines])

    # On transforme les positions en descripteurs et on les normalises :
    descripteurs = compute_local_descriptors(points)
    descripteurs = StandardScaler().fit_transform(descripteurs)


    # Le rouge vaut 1 et le bleu vaut 0.
    etiquettes = (labels[:, 0] == 255).astype(int)
    
    X_data = torch.from_numpy(descripteurs).type(torch.float)
    y_data = torch.from_numpy(etiquettes.reshape(-1, 1)).type(torch.float)

    return X_data, y_data, points


def to_loader_unique(X_data, y_data):
    # CREATION DU DATASET ET DES DATALOADERS
    X_train, X_test, y_train, y_test = train_test_split(X_data, y_data, test_size=0.2, random_state=42)
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)
    trainloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    testloader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    return trainloader, testloader


def save_ply(points, labels, output_path):
    """Enregistre les points et leurs étiquettes binaires dans un fichier PLY."""
    if isinstance(points, torch.Tensor):
        points = points.detach().cpu().numpy()
    else:
        points = np.asarray(points)

    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()
    else:
        labels = np.asarray(labels)
    labels = labels.reshape(-1)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points doit être un tableau de forme (n, 3)")
    if len(points) != len(labels):
        raise ValueError("Le nombre de points et d'étiquettes doit être identique")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Les étiquettes doivent être 0 (bleu) ou 1 (rouge)")

    colors = np.where(
        labels[:, None] == 0,
        np.array([0, 90, 255]),
        np.array([255, 0, 0]),
    )
    output_path = Path(output_path)

    with output_path.open("w", encoding="ascii") as ply_file:
        ply_file.write(
            "ply\n"
            "format ascii 1.0\n"
            "comment 10 formes 3D - rouge = arete, bleu = surface\n"
            f"element vertex {len(points)}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        )
        for point, color in zip(points, colors):
            ply_file.write(
                f"{point[0]} {point[1]} {point[2]} "
                f"{color[0]} {color[1]} {color[2]}\n"
            )

    return output_path


def to_loader_all(all=True):
    pass

def save_model(model : nn.Module, name : str):    
    model_path = Path("models")
    model_path.mkdir(parents=True, exist_ok=True)

    model_name = name+".pth"

    torch.save(obj=model.state_dict(), f=model_path / model_name)

