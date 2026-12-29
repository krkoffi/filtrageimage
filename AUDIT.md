# Audit du TP de filtrage

Décembre 2026. Code d'origine : `prog_tp04.ipynb`, image `lena24.bmp`.

## Ce qui ne marchait pas ou était fragile

- **Chemin cassé.** Le carnet ouvrait `../lena24.bmp`, alors que l'image est à côté du carnet : il échouait dès la première cellule, sauf sur le poste d'origine.
- **Bruit gaussien hors bornes.** `img + alpha * np.random.normal(...)` rendait des flottants négatifs ou supérieurs à 255 ; `imshow` recadrait l'affichage sans le dire, et les filtres travaillaient sur des valeurs impossibles.
- **Bordures jamais filtrées.** Les boucles commençaient à 1 et finissaient à n − 1 : la première et la dernière ligne et colonne restaient bruitées.
- **Titres faux.** « PS : 1000 B et 1000 N » sous une image bruitée avec 5 000 pixels de chaque.
- **Résultats non reproductibles.** Aucun générateur aléatoire n'était initialisé : chaque exécution donnait d'autres images, et la conclusion reposait sur un tirage.
- **Comparaison à l'œil seulement.** La conclusion sur le bruit gaussien (« différence non perceptible ») n'était pas mesurée.
- **Lenteur.** Doubles boucles Python sur 262 144 pixels pour chaque filtre et la conversion en gris (plusieurs secondes par image, contre quelques millisecondes vectorisé).
- **README** : modèle GitLab par défaut, jamais rempli.
- **Image Lena.** C'est un extrait d'une photo de Playboy (1972), sous droits, publié ici dans un dépôt public. L'IEEE n'accepte plus les articles qui l'utilisent depuis avril 2024. Elle a été retirée du dépôt (elle reste dans l'historique git) et remplacée par une image du domaine public.

## Ce qui a été fait

- Module `filtrage/` : conversions, bruits, quatre filtres, PSNR et SSIM, vectorisés.
- Densité de poivre et sel en proportion, bruit gaussien en écart type, graine en paramètre.
- Deux filtres de plus : gaussien et médian adaptatif.
- Comparaison chiffrée en ligne de commande et dans le carnet ; conclusion du TP vérifiée et nuancée.
- 14 tests, dont l'égalité avec `scipy.ndimage` et scikit-image ; intégration continue qui exécute aussi le carnet.

## Pour aller plus loin

- Filtres préservant les contours : bilatéral, moyennes non locales (`skimage.restoration`).
- Estimer automatiquement le type et le niveau de bruit avant de choisir le filtre.
