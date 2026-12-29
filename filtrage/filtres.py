"""Filtres de débruitage vectorisés. Les bords sont traités par symétrie, comme
`scipy.ndimage` en mode « reflect » : plus aucune bordure n'est laissée telle quelle."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _fenetres(img: np.ndarray, taille: int) -> np.ndarray:
    if taille < 1 or taille % 2 == 0:
        raise ValueError("la taille du filtre doit être un entier impair")
    r = taille // 2
    if img.ndim == 3:
        etendue = np.pad(img, ((r, r), (r, r), (0, 0)), mode="symmetric")
        return sliding_window_view(etendue, (taille, taille), axis=(0, 1))
    etendue = np.pad(img, r, mode="symmetric")
    return sliding_window_view(etendue, (taille, taille))


def _vers_type(valeurs: np.ndarray, modele: np.ndarray) -> np.ndarray:
    if modele.dtype == np.uint8:
        return np.clip(np.round(valeurs), 0, 255).astype(np.uint8)
    return valeurs.astype(modele.dtype)


def filtre_moyenneur(img: np.ndarray, taille: int = 3) -> np.ndarray:
    """Moyenne sur une fenêtre carrée."""
    return _vers_type(_fenetres(img, taille).mean(axis=(-2, -1)), img)


def filtre_median(img: np.ndarray, taille: int = 3) -> np.ndarray:
    """Médiane sur une fenêtre carrée."""
    return _vers_type(np.median(_fenetres(img, taille), axis=(-2, -1)), img)


def filtre_gaussien(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Convolution séparable par une gaussienne tronquée à 3 sigma."""
    r = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-r, r + 1)
    noyau = np.exp(-x**2 / (2 * sigma**2))
    noyau /= noyau.sum()
    valeurs = img.astype(np.float64)
    for axe in (0, 1):
        largeur = [(0, 0)] * valeurs.ndim
        largeur[axe] = (r, r)
        etendue = np.pad(valeurs, largeur, mode="symmetric")
        valeurs = (sliding_window_view(etendue, 2 * r + 1, axis=axe) * noyau).sum(axis=-1)
    return _vers_type(valeurs, img)


def filtre_median_adaptatif(img: np.ndarray, taille_max: int = 7) -> np.ndarray:
    """Pour le poivre et sel : seuls les pixels à 0 ou 255 sont remplacés, par la médiane
    de leurs voisins intacts, en élargissant la fenêtre jusqu'à `taille_max` si besoin.
    Les autres pixels sont gardés tels quels, ce qui préserve les détails."""
    if img.dtype != np.uint8 or img.ndim != 2:
        raise ValueError("image en niveaux de gris uint8 attendue")
    sortie = img.copy()
    a_corriger = (img == 0) | (img == 255)
    for taille in range(3, taille_max + 1, 2):
        if not a_corriger.any():
            break
        fen = _fenetres(img, taille).astype(np.float64)
        intacts = (fen > 0) & (fen < 255)
        fen[~intacts] = np.nan
        avec_voisins = a_corriger & intacts.any(axis=(-2, -1))
        if avec_voisins.any():
            med = np.nanmedian(fen[avec_voisins], axis=(-2, -1))
            sortie[avec_voisins] = np.round(med).astype(np.uint8)
            a_corriger &= ~avec_voisins
    if a_corriger.any():
        sortie[a_corriger] = filtre_median(img, taille_max)[a_corriger]
    return sortie
