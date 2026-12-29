"""Conversions et manipulations de canaux sur des images RGB (tableaux H x L x 3, uint8)."""

import numpy as np


def gris_moyenne(rgb: np.ndarray) -> np.ndarray:
    """Moyenne simple des trois canaux, comme dans le TP d'origine."""
    return np.round(rgb[..., :3].astype(np.float64).mean(axis=2)).astype(np.uint8)


def gris_luminance(rgb: np.ndarray) -> np.ndarray:
    """Luminance ITU-R BT.601 (0,299 R + 0,587 G + 0,114 B), celle de Pillow en mode « L »."""
    poids = np.array([0.299, 0.587, 0.114])
    return np.clip(np.round(rgb[..., :3].astype(np.float64) @ poids), 0, 255).astype(np.uint8)


def garder_canaux(rgb: np.ndarray, canaux: str) -> np.ndarray:
    """Met à zéro les canaux absents de `canaux` (par exemple « R », « RG »)."""
    sortie = rgb.copy()
    for i, nom in enumerate("RGB"):
        if nom not in canaux.upper():
            sortie[..., i] = 0
    return sortie


def permuter_canaux(rgb: np.ndarray, ordre: str) -> np.ndarray:
    """Réordonne les canaux : `ordre="GBR"` place G en rouge, B en vert, R en bleu."""
    return rgb[..., ["RGB".index(c) for c in ordre.upper()]]
