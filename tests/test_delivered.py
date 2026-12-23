import numpy as np

from narcissus.images.delivered import CEILING, as_delivered, cosmic_rays, sky_level
from narcissus.survey.surveys.unions_conditions import GAIN, READ_NOISE


def chip(light=0.0, rays=0.0, rms=13.0, shape=(1000, 2048)):
    normal = np.random.default_rng(1).standard_normal(shape)
    return as_delivered(np.full(shape, light), rms, sky_level(rms), normal, rays)


def test_noise_has_the_asked_rms_and_grows_with_light():
    blank = chip()
    assert blank.dtype == np.int16
    assert abs(blank.std() / 13 - 1) < 3e-3
    np.testing.assert_allclose(blank.mean() / GAIN + (READ_NOISE / GAIN) ** 2, 13**2, rtol=1e-3)
    assert abs(chip(light=1000.0).var() - blank.var() - 1000 / GAIN) < 8


def test_ceiling():
    assert (chip(light=1e5) == CEILING).all()


def test_same_noise_under_another_image():
    # A ray adds its own light and leaves the noise.
    rays = np.zeros((1000, 2048))
    rays[10, 20] = 500
    difference = chip(rays=rays).astype(int) - chip()
    assert difference[10, 20] == 500
    assert np.count_nonzero(difference) == 1


def test_cosmic_rays_follow_the_real_counts_and_sizes():
    shape = np.array([[3, 3], [3, 4]])
    core = np.zeros(21, bool)
    core[4] = core[14:16] = True  # one pixel in the first patch, two in the second
    library = dict(light=np.where(core, 50.0, 0.0), core=core, shape=shape, size_all=np.array([1, 2, 2, 2]),
                   n_per_ccd=np.array([4000]), good=np.array([1000 * 2048 // 2]))
    out = cosmic_rays(library, np.random.default_rng(2), (1000, 2048))
    assert abs(out.sum() / 50 / (8000 * 1.75) - 1) < 0.02
