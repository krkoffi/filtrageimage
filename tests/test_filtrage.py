import numpy as np
import pytest
from PIL import Image

import filtrage as f
from filtrage.comparer import IMAGE_PAR_DEFAUT, comparer

ndimage = pytest.importorskip("scipy.ndimage")


@pytest.fixture(scope="module")
def rgb():
    return np.array(Image.open(IMAGE_PAR_DEFAUT).convert("RGB"))


@pytest.fixture(scope="module")
def gris(rgb):
    return f.gris_luminance(rgb)[:128, :128]


def test_gris_luminance_identique_a_pillow(rgb):
    pillow = np.array(Image.fromarray(rgb).convert("L")).astype(int)
    assert np.abs(f.gris_luminance(rgb).astype(int) - pillow).max() <= 1


def test_gris_moyenne_sans_debordement():
    blanc = np.full((2, 2, 3), 255, np.uint8)
    assert (f.gris_moyenne(blanc) == 255).all()


def test_canaux(rgb):
    rouge = f.garder_canaux(rgb, "R")
    assert (rouge[..., 1:] == 0).all() and (rouge[..., 0] == rgb[..., 0]).all()
    gbr = f.permuter_canaux(rgb, "GBR")
    assert (gbr[..., 0] == rgb[..., 1]).all() and (gbr[..., 2] == rgb[..., 0]).all()


def test_poivre_sel_densite_et_reproductible(gris):
    a = f.bruit_poivre_sel(gris, 0.2, 1)
    assert a is not gris and not (a == gris).all()
    touches = np.mean(a != gris)
    assert 0.15 < touches < 0.21
    assert (a == f.bruit_poivre_sel(gris, 0.2, 1)).all()
    with pytest.raises(ValueError):
        f.bruit_poivre_sel(gris, 1.5)


def test_gaussien_reste_dans_les_bornes(gris):
    b = f.bruit_gaussien(gris, 80, 0)
    assert b.dtype == np.uint8
    assert abs(float(np.std(b.astype(float) - gris)) - 80) < 25


@pytest.mark.parametrize("taille", [3, 5])
def test_moyenneur_et_median_comme_scipy(gris, taille):
    attendu_moy = ndimage.uniform_filter(gris.astype(float), taille, mode="reflect")
    assert np.abs(f.filtre_moyenneur(gris, taille).astype(float) - attendu_moy).max() <= 0.5 + 1e-9
    assert (f.filtre_median(gris, taille) == ndimage.median_filter(gris, taille, mode="reflect")).all()


def test_gaussien_comme_scipy(gris):
    attendu = ndimage.gaussian_filter(gris.astype(float), 1.0, mode="reflect", truncate=3.0)
    assert np.abs(f.filtre_gaussien(gris.astype(float), 1.0) - attendu).max() < 1e-9


def test_filtre_couleur(rgb):
    petit = rgb[:32, :32]
    sortie = f.filtre_median(petit, 3)
    assert sortie.shape == petit.shape
    assert (sortie[..., 1] == f.filtre_median(petit[..., 1], 3)).all()


def test_taille_paire_refusee(gris):
    with pytest.raises(ValueError):
        f.filtre_moyenneur(gris, 4)


def test_median_adaptatif_meilleur_sur_poivre_sel(gris):
    bruitee = f.bruit_poivre_sel(gris, 0.2, 3)
    assert f.psnr(gris, f.filtre_median_adaptatif(bruitee)) > f.psnr(gris, f.filtre_median(bruitee)) + 3
    assert np.isin(f.filtre_median_adaptatif(bruitee), [0, 255]).mean() < 0.01


def test_psnr():
    a = np.zeros((4, 4), np.uint8)
    assert f.psnr(a, a) == float("inf")
    b = a.copy(); b[0, 0] = 16
    assert f.psnr(a, b) == pytest.approx(10 * np.log10(255**2 / 16))


def test_ssim_comme_scikit_image(gris):
    metriques = pytest.importorskip("skimage.metrics")
    bruitee = f.bruit_gaussien(gris, 20, 0)
    attendu = metriques.structural_similarity(gris, bruitee, gaussian_weights=True, sigma=1.5,
                                              use_sample_covariance=False, data_range=255)
    assert f.ssim(gris, bruitee) == pytest.approx(attendu, abs=0.01)
    assert f.ssim(gris, gris) == pytest.approx(1.0)


def test_comparaison_confirme_le_tp(gris):
    lignes = {(l["bruit"], l["filtre"]): l for l in comparer(gris)}
    ps = "poivre et sel 5 %"
    assert lignes[(ps, "médian 3x3")]["psnr"] > lignes[(ps, "moyenneur 3x3")]["psnr"]
    assert all(l["psnr"] > lignes[(l["bruit"], "aucun")]["psnr"] for l in lignes.values()
               if l["filtre"] in ("moyenneur 3x3", "médian 3x3", "gaussien sigma 1"))
