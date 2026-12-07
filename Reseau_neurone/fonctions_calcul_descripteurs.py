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
    """À quoi ça correspond : La distance entre un point $p_i$ et le centre de gravité (barycentre) de ses 15 voisins, 
    souvent normalisée par la distance moyenne ou maximale aux voisins (ou par le rayon local).
    Pourquoi c'est simple et utile : Sur une surface régulière, le point est proche du centre de ses voisins ; 
    sur une arête vive ou un coin, le barycentre est « tiré » vers l'intérieur de la forme.
    """

    


def compute_surface_variation(points, indices_voisins):
    """À quoi ça correspond : La variation de surface (ou courbure locale) est calculée à partir des valeurs propres de la matrice de covariance des k voisins autour du barycentre.
    Pourquoi c'est simple et utile : Sur une surface plane, la variation de surface est proche de 0 ; sur une arête vive, elle est élevée.
    """
    pass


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
    


def compute_local_descriptors(points):
    """Calcule les descripteurs pour chaque point dans un nuage de points.
    En utilisant les fonctions définies si dessus.
    """
    # On récupère les indices des voisins et les distances
    indices_voisins, distances_voisins = recover_neighborhood(points)

    # CALCUL DES DESCRIPTEURS:

    # 1. La distance au barycentre des voisins
    centroid_offsets = compute_centroid_offset(points, indices_voisins, distances_voisins)
    # 2. La variation de surface
    surface_variations = compute_surface_variation(points, indices_voisins)
    # 3. La variation des normales
    liste_normales = compute_normal_variation(points, indices_voisins)
    
    