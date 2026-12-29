"""Compare les filtres sur une image : `python -m filtrage.comparer [image]`.

Pour chaque bruit, affiche le PSNR et le SSIM de l'image bruitée puis de chaque filtre."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from . import (bruit_gaussien, bruit_poivre_sel, filtre_gaussien, filtre_median,
               filtre_median_adaptatif, filtre_moyenneur, gris_luminance, psnr, ssim)

IMAGE_PAR_DEFAUT = Path(__file__).resolve().parent.parent / "images" / "astronaute.png"

BRUITS = {
    "poivre et sel 5 %": lambda g, rng: bruit_poivre_sel(g, 0.05, rng),
    "poivre et sel 20 %": lambda g, rng: bruit_poivre_sel(g, 0.20, rng),
    "gaussien sigma 15": lambda g, rng: bruit_gaussien(g, 15, rng),
    "gaussien sigma 30": lambda g, rng: bruit_gaussien(g, 30, rng),
}
FILTRES = {
    "moyenneur 3x3": lambda b: filtre_moyenneur(b, 3),
    "médian 3x3": lambda b: filtre_median(b, 3),
    "gaussien sigma 1": lambda b: filtre_gaussien(b, 1.0),
    "médian adaptatif": filtre_median_adaptatif,
}


def comparer(gris: np.ndarray, graine: int = 0) -> list[dict]:
    rng = np.random.default_rng(graine)
    lignes = []
    for nom_bruit, bruiter in BRUITS.items():
        bruitee = bruiter(gris, rng)
        lignes.append({"bruit": nom_bruit, "filtre": "aucun", "psnr": psnr(gris, bruitee), "ssim": ssim(gris, bruitee)})
        for nom_filtre, filtrer in FILTRES.items():
            res = filtrer(bruitee)
            lignes.append({"bruit": nom_bruit, "filtre": nom_filtre, "psnr": psnr(gris, res), "ssim": ssim(gris, res)})
    return lignes


def main(arguments=None) -> None:
    parseur = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parseur.add_argument("image", nargs="?", default=str(IMAGE_PAR_DEFAUT))
    parseur.add_argument("--graine", type=int, default=0)
    args = parseur.parse_args(arguments)
    gris = gris_luminance(np.array(Image.open(args.image).convert("RGB")))
    bruit_courant = None
    for l in comparer(gris, args.graine):
        if l["bruit"] != bruit_courant:
            bruit_courant = l["bruit"]
            print(f"\n{bruit_courant}")
        print(f"  {l['filtre']:<18} PSNR {l['psnr']:6.2f} dB   SSIM {l['ssim']:.3f}")


if __name__ == "__main__":
    main()
