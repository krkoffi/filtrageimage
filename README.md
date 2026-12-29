# Bruit et filtrage d'images

TP de traitement d'image en Python : conversions en niveaux de gris, manipulation des canaux, bruit poivre et sel et gaussien, débruitage. Les fonctions sont regroupées dans un petit module testé, et le carnet `prog_tp04.ipynb` refait le TP avec des mesures chiffrées.

## Démarrer

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
jupyter lab prog_tp04.ipynb
```

Comparaison chiffrée de tous les filtres, sans ouvrir le carnet :

```
python -m filtrage.comparer                 # image d'exemple
python -m filtrage.comparer ma_photo.jpg    # n'importe quelle image
```

## Ce que contient le module

- **Couleurs** :
  - `gris_luminance` (BT.601, comme Pillow) ;
  - `gris_moyenne` (version du TP) ;
  - `garder_canaux` ;
  - `permuter_canaux`.
- **Bruits reproductibles** (graine en paramètre) :
  - `bruit_poivre_sel(img, densite)` ;
  - `bruit_gaussien(img, sigma)`, toujours ramené dans [0, 255].
- **Filtres** vectorisés, bords traités par symétrie, en gris comme en couleur :
  - `filtre_moyenneur` ;
  - `filtre_median` ;
  - `filtre_gaussien` ;
  - `filtre_median_adaptatif` (spécialisé poivre et sel).
- **Mesures** :
  - `psnr` ;
  - `ssim`.

## Résultats sur l'image d'exemple

- **Poivre et sel, 5 % des pixels** :
  - médian 31,4 dB ;
  - médian adaptatif 39,5 dB ;
  - moyenneur 25,1 dB.
- **Bruit gaussien, sigma 30** :
  - gaussien 26,1 dB ;
  - moyenneur 25,7 dB ;
  - médian 25,3 dB.

Une médiane pour des impulsions, une moyenne pondérée pour un bruit diffus.

## Tests

```
pytest -q
```

Les filtres sont comparés à `scipy.ndimage`, le SSIM à scikit-image. Les tests, la comparaison et l'exécution complète du carnet tournent à chaque push.

## Image d'exemple

`images/astronaute.png` est la photo de l'astronaute Eileen Collins prise par la NASA, du domaine public, distribuée avec scikit-image. Elle remplace l'image « Lena » du TP d'origine (voir `AUDIT.md`).

## Licence

Code sous licence MIT, voir `LICENSE`. La photo `images/astronaute.png` reste dans le domaine public.
