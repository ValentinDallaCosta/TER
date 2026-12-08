import numpy as np
from scipy.spatial import cKDTree


# Données d'entrée : matrice de nb_points x 3, avec les coordonnées 3D de chaque point.

def recover_neighborhood(points, k=15):
    """Retourne les indices des k plus proches voisins pour chaque point dans un nuage de points.
    Sous la forme d'un tuple (indices_voisins, distances), où indices_voisins est une matrice de nb_points x k contenant les indices des k plus proches voisins pour chaque point.
    Et distances est une matrice de nb_points x k contenant les distances correspondantes.
    """
    tree = cKDTree(points)
    distances, indices_voisins = tree.query(points, k=k + 1)
    return indices_voisins[:, 1:], distances[:, 1:]  # On enlève le point lui-même (indice 0)


def compute_centroid_offset(points, indices_voisins, distances_voisins):
    """À quoi ça correspond : La distance entre un point $p_i$ et le centre de gravité (barycentre) de ses k voisins, 
    souvent normalisée par la distance moyenne ou maximale aux voisins (ou par le rayon local).
    Pourquoi c'est simple et utile : Sur une surface régulière, le point est proche du centre de ses voisins ; 
    sur une arête vive ou un coin, le barycentre est « tiré » vers l'intérieur de la forme.
    """
    centroid_offsets = []
    for i in range(points.shape[0]):
        voisins = indices_voisins[i]  # indices des voisins du point i courant
        liste_coordonnees_voisins = [points[ind_voisins, :] for ind_voisins in voisins]  # conversion en liste de coordonnées
        barycentre = np.mean(liste_coordonnees_voisins, axis=0)  # calcul du barycentre
        offset = np.linalg.norm(points[i] - barycentre)  # distance entre le point et le barycentre
        centroid_offsets.append(offset)
    return np.array(centroid_offsets)


def compute_surface_variation(points, indices_voisins):
    """À quoi ça correspond : La variation de surface (ou courbure locale) est calculée à partir des valeurs propres de la matrice de covariance des k voisins autour du barycentre.
    Pourquoi c'est simple et utile : Sur une surface plane, la variation de surface est proche de 0 ; sur une arête vive, elle est élevée.
    """
    surface_variations = []
    for i in range(points.shape[0]):
        voisins = points[indices_voisins[i]]  # voisins du point i courant
        barycentre = np.mean(voisins, axis=0)  # calcul du barycentre
        centered_voisins = voisins - barycentre  # centrage des voisins
        covariance_matrix = np.cov(centered_voisins, rowvar=False)  # matrice de covariance
        eigenvalues, _ = np.linalg.eig(covariance_matrix)  # valeurs propres
        surface_variation = np.min(eigenvalues) / np.sum(eigenvalues)  # variation de surface
        # On transforme en nombre réel pour eviter les complexes
        surface_variation = np.real(surface_variation)
        surface_variations.append(surface_variation)
    return np.array(surface_variations)


def compute_normal_variation(points, indices_voisins):
    """À quoi ça correspond : La variation des normales est calculée à partir de l'angle entre la normale du point et celles de ses voisins.
    Pourquoi c'est simple et utile : Sur une surface plane, les normales sont similaires ; sur une arête vive, elles varient fortement.
    """
    liste_normales = []
    for i in range(points.shape[0]):
        voisins = points[indices_voisins[i]] # voisin du point i courant
        # Calcul de la normale du point courant
        p0 = points[i]
        p1 = voisins[0]
        p2 = voisins[1]
        normale = np.cross(p1 - p0, p2 - p0)
        normale /= np.linalg.norm(normale)  # Normalisation
        liste_normales.append(normale)
    return np.array(liste_normales) # liste_normales[i] est la normale du point i
    


def compute_local_descriptors(points, nb_voisins=15):
    """Calcule les descripteurs pour chaque point dans un nuage de points.
    En utilisant les fonctions définies si dessus.
    """
    # On récupère les indices des voisins et les distances
    indices_voisins, distances_voisins = recover_neighborhood(points, k=nb_voisins)
    print(f"Indices des voisins : {indices_voisins.shape}, Distances : {distances_voisins.shape}")
    print(indices_voisins[0])
    # CALCUL DES DESCRIPTEURS:

    # 1. La distance au barycentre des voisins
    centroid_offsets = compute_centroid_offset(points, indices_voisins, distances_voisins)
    # 2. La variation de surface
    surface_variations = compute_surface_variation(points, indices_voisins)
    # 3. La variation des normales
    liste_normales = compute_normal_variation(points, indices_voisins)
    # Création de la matrice descripteurs
    descripteurs = np.hstack((centroid_offsets.reshape(-1, 1), surface_variations.reshape(-1, 1), liste_normales))
    # On normalise entre 0 et 1
    descripteurs = (descripteurs - np.min(descripteurs, axis=0)) / (np.max(descripteurs, axis=0) - np.min(descripteurs, axis=0))

    return descripteurs, centroid_offsets, surface_variations, liste_normales


positions = np.linspace(0, 1, 10)
test = np.array([
    (x, y, z)
    for x in positions
    for y in positions
    for z in positions
    if x in (0, 1) or y in (0, 1) or z in (0, 1)
])

print(test.shape)
descripteurs, centroid_offsets, surface_variations, liste_normales = compute_local_descriptors(test, nb_voisins=10)
print("Descripteurs calculés pour le nuage de points de test :")
#print(descripteurs)

# representation graphique en 3D du nuage de points et des normales
import matplotlib.pyplot as plt
plt.figure(figsize=(8, 8))
ax = plt.subplot(111, projection='3d')
# Nuage de points
ax.scatter(test[38:, 0], test[38:, 1], test[38:, 2], c='b', label='Points')

ax.scatter(test[22:28, 0], test[22:28, 1], test[22:28, 2], c='r', label='Points')
ax.scatter(test[32:38, 0], test[32:38, 1], test[32:38, 2], c='g', label='Points')
ax.set_title('Nuage de points et normales')
ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.legend()
plt.show()