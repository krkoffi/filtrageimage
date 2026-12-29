"""Bruits reproductibles : toujours passer un générateur ou une graine."""

import numpy as np


def _generateur(graine):
    return graine if isinstance(graine, np.random.Generator) else np.random.default_rng(graine)


def bruit_poivre_sel(img: np.ndarray, densite: float = 0.05, graine=None) -> np.ndarray:
    """Met une proportion `densite` des pixels à 0 ou à 255, moitié chacun."""
    if not 0 <= densite <= 1:
        raise ValueError("densite doit être comprise entre 0 et 1")
    rng = _generateur(graine)
    sortie = img.copy()
    tirage = rng.random(img.shape[:2])
    sortie[tirage < densite / 2] = 0
    sortie[(tirage >= densite / 2) & (tirage < densite)] = 255
    return sortie


def bruit_gaussien(img: np.ndarray, sigma: float = 30.0, graine=None) -> np.ndarray:
    """Ajoute un bruit gaussien d'écart type `sigma` et ramène le résultat dans [0, 255]."""
    rng = _generateur(graine)
    bruite = img.astype(np.float64) + rng.normal(0.0, sigma, img.shape)
    return np.clip(np.round(bruite), 0, 255).astype(np.uint8)
