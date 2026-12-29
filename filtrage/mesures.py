"""Mesures de qualité d'une image restaurée par rapport à l'originale."""

import numpy as np

from .filtres import filtre_gaussien


def psnr(reference: np.ndarray, image: np.ndarray, maximum: float = 255.0) -> float:
    """Rapport signal sur bruit de crête, en décibels (infini si les images sont identiques)."""
    eqm = np.mean((reference.astype(np.float64) - image.astype(np.float64)) ** 2)
    return float("inf") if eqm == 0 else float(10 * np.log10(maximum**2 / eqm))


def ssim(reference: np.ndarray, image: np.ndarray, maximum: float = 255.0) -> float:
    """Indice de similarité structurelle de Wang et al. (2004), fenêtre gaussienne de sigma 1,5,
    pour des images en niveaux de gris. 1 signifie identique."""
    x = reference.astype(np.float64)
    y = image.astype(np.float64)
    c1, c2 = (0.01 * maximum) ** 2, (0.03 * maximum) ** 2
    mx, my = filtre_gaussien(x, 1.5), filtre_gaussien(y, 1.5)
    vx = filtre_gaussien(x * x, 1.5) - mx * mx
    vy = filtre_gaussien(y * y, 1.5) - my * my
    cxy = filtre_gaussien(x * y, 1.5) - mx * my
    carte = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    return float(carte.mean())
