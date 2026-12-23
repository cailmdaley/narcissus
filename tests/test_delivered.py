import numpy as np

from narcissus.images.delivered import CEILING, amplifiers, as_delivered, cosmic_rays, sky_level

HEADER = dict(GAINA=1.5, GAINB=1.7, RDNOISEA=3.0, RDNOISEB=6.0)


def chip(light=0.0, rays=0.0, rms=13.0, shape=(1000, 2048)):
    gain, read_noise = amplifiers(HEADER)
    normal = np.random.default_rng(1).standard_normal(shape)
    sky = sky_level(rms, gain, read_noise)
    return as_delivered(np.full(shape, light), sky, gain, read_noise, normal, rays), sky


def test_noise_has_the_asked_rms_and_grows_with_light():
    blank, sky = chip()
    assert blank.dtype == np.int16
    a, b = blank[:, :1024], blank[:, 1024:]
    assert abs(blank.mean() - sky) < 0.05
    assert abs(np.sqrt((a.var() + b.var()) / 2) / 13 - 1) < 3e-3
    np.testing.assert_allclose([a.var(), b.var()], [sky / 1.5 + 4, sky / 1.7 + (6 / 1.7) ** 2], rtol=6e-3)
    bright, _ = chip(light=1000.0)
    assert abs(bright[:, :1024].var() - a.var() - 1000 / 1.5) < 8


def test_ceiling():
    assert (chip(light=1e5)[0] == CEILING).all()


def test_same_noise_under_another_image():
    # A ray adds its own light and leaves the noise.
    rays = np.zeros((1000, 2048))
    rays[10, 20] = 500
    difference = chip(rays=rays)[0].astype(int) - chip()[0]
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
