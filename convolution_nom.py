"""
=============================================================================
TP : Application des Filtres de Convolution sur les Images
Module  : convolution_nom.py
Cours   : ML2 IAILS6 — 2025-2026
=============================================================================
Ce fichier contient toutes les fonctions demandées dans le TP :
    - image_load()         : charger une image (gray ou RGB)
    - convolve_channel()   : convoluer un seul canal (2D)
    - apply_convolution()  : appliquer un filtre sur image gray ou RGB
    - display_images()     : afficher image originale + tous les filtres
    - Tous les noyaux (kernels) : flou, Sobel, netteté, contours, etc.
    - Application sur images gray et RGB + sauvegarde des résultats
=============================================================================
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
import os


# =============================================================================
# PARTIE 1 : CHARGEMENT DE L'IMAGE
# =============================================================================

def image_load(image_path: str, channel: int) -> np.ndarray:
    """
    Charge une image depuis le disque.

    Parameters
    ----------
    image_path : str
        Chemin vers le fichier image.
    channel : int
        1 = niveaux de gris (Gray), 3 = couleur (RGB).

    Returns
    -------
    image : np.ndarray
        Image chargée sous forme de tableau NumPy.
        Shape (H, W) pour gray, (H, W, 3) pour RGB.
    """
    # --- Assertions sur les entrées ---
    assert isinstance(image_path, str), "image_path doit être une chaîne de caractères"
    assert os.path.exists(image_path), f"Fichier introuvable : {image_path}"
    assert channel in [1, 3], "channel doit être 1 (Gray) ou 3 (RGB)"

    if channel == 1:
        # Charger en niveaux de gris
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        assert image is not None, "Erreur : Impossible de charger l'image en niveaux de gris"
        # Vérifier que c'est bien une image 2D
        assert len(image.shape) == 2, "L'image gray doit être 2D (H, W)"

    else:  # channel == 3
        # Charger en couleur (OpenCV charge en BGR → convertir en RGB)
        image = cv2.imread(image_path)
        assert image is not None, "Erreur : Impossible de charger l'image RGB"
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Vérifier que c'est bien une image 3D avec 3 canaux
        assert len(image.shape) == 3, "L'image RGB doit être 3D (H, W, 3)"
        assert image.shape[2] == 3, "L'image RGB doit avoir exactement 3 canaux"

    return image


# =============================================================================
# PARTIE 2 : CONVOLUTION D'UN SEUL CANAL
# =============================================================================

def convolve_channel(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Applique la convolution sur un seul canal 2D (image en niveaux de gris).

    Parameters
    ----------
    image  : np.ndarray — Image 2D de shape (H, W)
    kernel : np.ndarray — Noyau 2D de shape (kH, kW)

    Returns
    -------
    output : np.ndarray — Image filtrée de shape (H, W), dtype float32
    """
    # --- Assertions sur les entrées ---
    assert isinstance(image, np.ndarray), "L'image doit être un tableau NumPy"
    assert isinstance(kernel, np.ndarray), "Le noyau doit être un tableau NumPy"
    assert len(image.shape) == 2, "L'image doit être 2D (un seul canal)"
    assert len(kernel.shape) == 2, "Le noyau doit être une matrice 2D"
    assert image.shape[0] >= kernel.shape[0], "L'image est trop petite pour le noyau en hauteur"
    assert image.shape[1] >= kernel.shape[1], "L'image est trop petite pour le noyau en largeur"

    # Dimensions de l'image et du noyau
    img_height, img_width = image.shape
    kernel_height, kernel_width = kernel.shape

    # Calcul du padding nécessaire pour conserver la même taille en sortie
    pad_height = kernel_height // 2
    pad_width  = kernel_width  // 2

    # Ajouter le padding (zéros autour de l'image)
    padded_image = np.pad(
        image,
        ((pad_height, pad_height), (pad_width, pad_width)),
        mode='constant',   # mode='constant' → remplir avec des 0
        constant_values=0
    )

    # Tableau de sortie (même taille que l'image d'entrée)
    output = np.zeros_like(image, dtype=np.float32)

    # Boucle sur chaque pixel : on calcule la somme pondérée de la région voisine
    for i in range(img_height):
        for j in range(img_width):
            # Extraire la région locale (même taille que le noyau)
            region = padded_image[i : i + kernel_height, j : j + kernel_width]
            # Multiplication élément par élément + somme = convolution
            output[i, j] = np.sum(region * kernel)

    # --- Assertions sur la sortie ---
    assert output.shape == image.shape, \
        f"Taille sortie incorrecte : attendu {image.shape}, obtenu {output.shape}"

    return output


# =============================================================================
# PARTIE 3 : CONVOLUTION COMPLÈTE (GRAY ET RGB)
# =============================================================================

def apply_convolution(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Applique un filtre de convolution sur une image (gray ou RGB).

    Parameters
    ----------
    image  : np.ndarray — Image 2D (H,W) ou 3D (H,W,3)
    kernel : np.ndarray — Noyau 2D carré de taille impaire

    Returns
    -------
    output : np.ndarray — Image filtrée, dtype uint8, même shape que l'entrée
    """
    # --- Assertions sur les entrées ---
    assert isinstance(image, np.ndarray),  "L'image doit être un tableau NumPy"
    assert isinstance(kernel, np.ndarray), "Le noyau doit être un tableau NumPy"
    assert len(kernel.shape) == 2,         "Le noyau doit être une matrice 2D"
    assert kernel.shape[0] == kernel.shape[1], "Le noyau doit être carré"
    assert kernel.shape[0] % 2 == 1,       "Le noyau doit avoir une taille impaire"
    assert len(image.shape) in [2, 3],     "L'image doit être 2D (gray) ou 3D (RGB)"

    if len(image.shape) == 3:
        # ---- Image RGB : appliquer le filtre sur chaque canal séparément ----
        assert image.shape[2] == 3, "L'image RGB doit avoir 3 canaux"

        height, width, channels = image.shape
        output = np.zeros_like(image, dtype=np.float32)

        for c in range(channels):
            output[:, :, c] = convolve_channel(image[:, :, c], kernel)

        # --- Assertion sur la sortie ---
        assert output.shape == image.shape, \
            f"Taille sortie incorrecte : attendu {image.shape}, obtenu {output.shape}"

    else:
        # ---- Image en niveaux de gris ----
        output = convolve_channel(image, kernel)

        # --- Assertion sur la sortie ---
        assert output.shape == image.shape, \
            f"Taille sortie incorrecte : attendu {image.shape}, obtenu {output.shape}"

    # Clipper les valeurs dans [0, 255] et convertir en uint8
    output = np.clip(output, 0, 255).astype(np.uint8)

    return output


# =============================================================================
# PARTIE 4 : AFFICHAGE DES RÉSULTATS
# =============================================================================

def display_images(original: np.ndarray, filtered: np.ndarray, title: str) -> None:
    """
    Affiche l'image originale et l'image filtrée côte à côte.

    Parameters
    ----------
    original : np.ndarray — Image originale
    filtered : np.ndarray — Image après application du filtre
    title    : str        — Titre du filtre appliqué
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    # Détecter si l'image est gray ou RGB pour l'affichage
    is_gray = (len(original.shape) == 2)

    axes[0].imshow(original, cmap='gray' if is_gray else None)
    axes[0].set_title("Image originale", fontsize=13)
    axes[0].axis('off')

    axes[1].imshow(filtered, cmap='gray' if len(filtered.shape) == 2 else None)
    axes[1].set_title(title, fontsize=13)
    axes[1].axis('off')

    plt.tight_layout()
    plt.show()


def display_all_filters(original: np.ndarray, filtered_dict: dict, suptitle: str = "") -> None:
    """
    Affiche l'image originale + tous les filtres dans une seule figure.

    Parameters
    ----------
    original     : np.ndarray — Image originale
    filtered_dict: dict       — {"Nom du filtre": image_filtrée, ...}
    suptitle     : str        — Titre global de la figure
    """
    n = len(filtered_dict) + 1  # +1 pour l'originale
    ncols = 4
    nrows = (n + ncols - 1) // ncols  # Calculer le nombre de lignes nécessaires

    is_gray = (len(original.shape) == 2)

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axes = axes.flatten()  # Mettre tous les axes dans une liste plate

    # Afficher l'image originale en premier
    axes[0].imshow(original, cmap='gray' if is_gray else None)
    axes[0].set_title("Original", fontsize=11, fontweight='bold')
    axes[0].axis('off')

    # Afficher chaque filtre
    for idx, (name, img) in enumerate(filtered_dict.items(), start=1):
        axes[idx].imshow(img, cmap='gray' if len(img.shape) == 2 else None)
        axes[idx].set_title(name, fontsize=10)
        axes[idx].axis('off')

    # Masquer les axes vides
    for idx in range(n, len(axes)):
        axes[idx].set_visible(False)

    if suptitle:
        fig.suptitle(suptitle, fontsize=14, fontweight='bold', y=1.01)

    plt.tight_layout()
    plt.savefig(f"results/all_filters_{suptitle.replace(' ', '_')}.png",
                bbox_inches='tight', dpi=100)
    plt.show()
    print(f"Figure sauvegardée : results/all_filters_{suptitle.replace(' ', '_')}.png")


# =============================================================================
# PARTIE 5 : DÉFINITION DE TOUS LES NOYAUX (KERNELS)
# =============================================================================

def get_all_kernels() -> dict:
    """
    Retourne un dictionnaire de tous les noyaux de convolution.

    Returns
    -------
    kernels : dict — {"Nom": np.ndarray, ...}
    """

    # ---- 1. Filtre de flou (moyenne / box blur) ----
    blur_3x3 = np.ones((3, 3), dtype=np.float32) / 9.0

    blur_5x5 = np.ones((5, 5), dtype=np.float32) / 25.0

    blur_7x7 = np.ones((7, 7), dtype=np.float32) / 49.0

    # ---- 2. Filtre Gaussien (flou plus naturel) ----
    gaussian_3x3 = np.array([
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]
    ], dtype=np.float32) / 16.0

    gaussian_5x5 = np.array([
        [1,  4,  7,  4, 1],
        [4, 16, 26, 16, 4],
        [7, 26, 41, 26, 7],
        [4, 16, 26, 16, 4],
        [1,  4,  7,  4, 1]
    ], dtype=np.float32) / 273.0

    # ---- 3. Filtre Sobel horizontal (contours horizontaux) ----
    sobel_horizontal = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=np.float32)

    # ---- 4. Filtre Sobel vertical (contours verticaux) ----
    sobel_vertical = np.array([
        [-1, -2, -1],
        [ 0,  0,  0],
        [ 1,  2,  1]
    ], dtype=np.float32)

    # ---- 5. Laplacien (détection de contours omnidirectionnelle) ----
    laplacian = np.array([
        [ 0,  1,  0],
        [ 1, -4,  1],
        [ 0,  1,  0]
    ], dtype=np.float32)

    # ---- 6. Filtre de netteté (Sharpen) ----
    sharpen = np.array([
        [ 0, -1,  0],
        [-1,  5, -1],
        [ 0, -1,  0]
    ], dtype=np.float32)

    # ---- 7. Filtre Emboss (effet de relief) ----
    emboss = np.array([
        [-2, -1, 0],
        [-1,  1, 1],
        [ 0,  1, 2]
    ], dtype=np.float32)

    # ---- 8. Filtre identité (ne change rien) ----
    identity = np.array([
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0]
    ], dtype=np.float32)

    # ---- 9. Filtre Outline (contours forts) ----
    outline = np.array([
        [-1, -1, -1],
        [-1,  8, -1],
        [-1, -1, -1]
    ], dtype=np.float32)

    # ---- 10. Prewitt horizontal ----
    prewitt_h = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]
    ], dtype=np.float32)

    # ---- 11. Prewitt vertical ----
    prewitt_v = np.array([
        [-1, -1, -1],
        [ 0,  0,  0],
        [ 1,  1,  1]
    ], dtype=np.float32)

    # ---- 12. Filtres aléatoires (avec seed fixe pour reproductibilité) ----
    np.random.seed(42)  # Seed fixe pour avoir les mêmes résultats à chaque fois

    # Filtre aléatoire 3x3 (normalisé pour éviter les valeurs extrêmes)
    rand_3x3 = np.random.randn(3, 3).astype(np.float32)
    rand_3x3 = rand_3x3 / np.abs(rand_3x3).sum()  # Normalisation

    # Filtre aléatoire 5x5
    rand_5x5 = np.random.randn(5, 5).astype(np.float32)
    rand_5x5 = rand_5x5 / np.abs(rand_5x5).sum()

    # Filtre aléatoire 7x7
    rand_7x7 = np.random.randn(7, 7).astype(np.float32)
    rand_7x7 = rand_7x7 / np.abs(rand_7x7).sum()

    # Regrouper tous les noyaux dans un dictionnaire
    kernels = {
        "Blur 3x3"          : blur_3x3,
        "Blur 5x5"          : blur_5x5,
        "Blur 7x7"          : blur_7x7,
        "Gaussian 3x3"      : gaussian_3x3,
        "Gaussian 5x5"      : gaussian_5x5,
        "Sobel Horizontal"  : sobel_horizontal,
        "Sobel Vertical"    : sobel_vertical,
        "Laplacian"         : laplacian,
        "Sharpen"           : sharpen,
        "Emboss"            : emboss,
        "Identity"          : identity,
        "Outline"           : outline,
        "Prewitt H"         : prewitt_h,
        "Prewitt V"         : prewitt_v,
        "Random 3x3"        : rand_3x3,
        "Random 5x5"        : rand_5x5,
        "Random 7x7"        : rand_7x7,
    }

    return kernels


# =============================================================================
# PARTIE 6 : SCRIPT PRINCIPAL
# =============================================================================

def main():
    """
    Script principal : charge les images, applique tous les filtres,
    affiche et sauvegarde les résultats.
    """

    # ---- Créer le dossier de résultats ----
    os.makedirs("results", exist_ok=True)

    # ---- Chemins des images ----
    GRAY_PATH = "images/test_gray.png"
    RGB_PATH  = "images/test_rgb.png"

    # ---- Charger les images ----
    print("=" * 60)
    print("Chargement des images...")
    gray_image = image_load(GRAY_PATH, channel=1)
    rgb_image  = image_load(RGB_PATH,  channel=3)
    print(f"  Image grise : shape={gray_image.shape}, dtype={gray_image.dtype}")
    print(f"  Image RGB   : shape={rgb_image.shape},  dtype={rgb_image.dtype}")
    print("=" * 60)

    # ---- Récupérer tous les noyaux ----
    kernels = get_all_kernels()
    print(f"Nombre de filtres à appliquer : {len(kernels)}")
    print("=" * 60)

    # ---- Appliquer tous les filtres sur l'image grise ----
    print("\nApplication des filtres sur l'image grise...")
    gray_results = {}
    for name, kernel in kernels.items():
        filtered = apply_convolution(gray_image, kernel)
        gray_results[name] = filtered
        # Sauvegarder chaque résultat
        save_name = name.replace(" ", "_").lower()
        cv2.imwrite(f"results/gray_{save_name}.png", filtered)
        print(f"  ✓ {name}")

    # ---- Appliquer tous les filtres sur l'image RGB ----
    print("\nApplication des filtres sur l'image RGB...")
    rgb_results = {}
    for name, kernel in kernels.items():
        filtered = apply_convolution(rgb_image, kernel)
        rgb_results[name] = filtered
        # OpenCV sauvegarde en BGR → convertir avant de sauvegarder
        save_name = name.replace(" ", "_").lower()
        cv2.imwrite(f"results/rgb_{save_name}.png",
                    cv2.cvtColor(filtered, cv2.COLOR_RGB2BGR))
        print(f"  ✓ {name}")

    # ---- Afficher tous les résultats en une seule figure ----
    print("\nAffichage des résultats...")
    display_all_filters(gray_image, gray_results, suptitle="Gray Image")
    display_all_filters(rgb_image,  rgb_results,  suptitle="RGB Image")

    print("\n✅ Tous les résultats ont été sauvegardés dans le dossier 'results/'")
    print("=" * 60)


# Point d'entrée du script
if __name__ == "__main__":
    main()
