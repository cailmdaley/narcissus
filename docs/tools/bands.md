# `five_band`: a simulated tile in u, g, r, i, and z

`narcissus.images.five_band` draws the `r` exposures and the `u`, `g`, `i`, and `z` coadds of a pair of UNIONS tiles from one truth file, under several shears with the same galaxies and noise.
The tiles go through ShapePipe's five-band photometry, photometric redshifts, and joint shape fits like real ones.
`sp_validation.image_sims.generate` calls it for calibration runs.

## Usage

Run it in a Slurm allocation inside `sp_validation`'s container, with the ShapePipe checkout first on `PYTHONPATH`:

```python
from narcissus.images.five_band import draw_five_band_block

drawn = draw_five_band_block(
    "block.json", "SET", "00",                                  # the tiles, where to write, and a name for the pair
    prior_path="residual_prior.npz", counts="deep_counts_and_colors.npz", delivered="cosmic_rays.npz",
    arms=["1p2z", "1m2z"], dust_map="sfd_ebv.fits", real_dir="TILES", donor_catalogue="final_cat-254.289.hdf5",
    workers=16,
)
```

The block names the real tile that the pair takes after, the bands that the survey has of it besides `r`, and the ShapePipe that will measure the pair: `"donor": "254.289", "bands": ["u", "g", "i", "z"], "shapepipe": "aa8671542"`. Pan-STARRS $z$ is `z2`. The function stops if one is missing, or if `$SHAPEPIPE_COMMIT` is another commit.

It returns the paths of what it wrote: truth, bright stars, images, Gaia catalogs, and a dust map.
Name the last two and the coadds in ShapePipe's run config, then call [`run_shapepipe`](measure.md):

```python
config["gaia_colour_cat"] = "SET/gaia/00/gaia_stars.npz"        # keeps the PSF's color dependence on
config["photometry"] = {"band_dirs": ["SET/images/00/1p2z/bands"], "bands": "u,g,r,i,z",
                        "dust_map": "SET/dust/00.fits", "photoz_weights": BUNDLE}
```

A tile under four shears takes about 3 minutes to draw on 8 cores; ShapePipe then takes about 20 minutes on 16 cores per shear.
Draw with the ShapePipe checkout that will measure the tiles: the Subaru PSF and the color terms of the `r` PSF come from it.

## What is drawn

- **Galaxies** are those of SKiLLS, shifted to the counts of COSMOS2020 and CANDELS in each redshift slice, with COSMOS2020 colors, converted to CFIS $r$ and Pan-STARRS $i$ by a template fit at each galaxy's redshift, and corrected for that catalog's drift of color with brightness (`truth.COLOR_DRIFT`). Concentrated galaxies get the redder ones, and beyond $z = 1.25$ so do larger ones, as in Euclid. Physical close companions (`images.companions.place_companions`, fitted to Euclid Q1 and validated blind on Hubble COSMOS) move 4.9% of redshift-matched galaxies within 0.3 to 4.0″ of brighter hosts before the exposure-footprint cut, conserving magnitude counts identically and assigning 300 km/s pairwise velocities so pairs shear together in `shear_in_groups`; `companions=False` leaves raw SKiLLS positions unchanged. Each galaxy is a bluer, flatter disk and, above Sérsic index 1, a redder, rounder bulge with the same center (`images.morphology`). The bulge's share of the light is such that one Sérsic profile fitted to the drawn galaxy returns the catalog's index: exactly up to index 1, 0.03 too high at index 2 for a half-light radius of 0.25″, and 0.3 too high there for 0.55″; `single_component=True` draws one profile that is the same in every band.
- **Stars** have TRILEGAL's magnitudes and the colors of real UNIONS stars of the same $r$. Of these, 3.9% are pairs of stars 0.15 to 3″ apart, at the rate measured in Gaia DR4; `star_PAIR` in the truth file links the two, and `binaries=False` turns them off. In `g` and `z`, each star moves from its `r` position by a Gaia DR4 proper motion drawn for its $g - r$ color over the years between the donor's Subaru visits and MegaCam exposures; `proper_motion=False` holds stars fixed. Stars brighter than $r = 17.5$ are Gaia's, at their real positions ([`bright_stars`](bright_stars.md)).
- **The `r` PSF** follows each object's color through seeing, optics, and refraction ([`psf`](psf.md)).
- **The `g` and `z` PSF** follows each object's color as real stars do: from the bluest to the reddest stars its area changes by 1.2% in `g` and 0.2% in `z`. ShapePipe corrects its `g` model for this and has no term in `z`. `achromatic=True` turns color off in every band.
- **The coadds** take their depth, zero point, two-dimensional noise covariance, unusable pixels, and PSF from a real tile, the `donor`: Hyper Suprime-Cam's own coadd PSF in `g` and `z`, stacked stars in `u`, `i`, and `z2`. The `g` and `z` PSF counts the visits that the donor holds at each place, by ShapePipe's rules, and the coadd carries the donor's mask planes and its steps in depth, so ShapePipe has to find the missing visits as on the sky. In every coadd band, the noise follows the median two-dimensional covariance of 200-pixel blank-sky cells out to 8 pixels, minus the light of faint unmasked sources, with the zero point measured on the donor's stars (and, in `g` and `z`, the donor's slope of pixel variance with noise).
- **Light beyond the PSF model.** Real stars in `g` and `z` shine on where Hyper Suprime-Cam's PSF model ends, at 2 to 3.4″. ShapePipe's `missing_light` measures that light on the donor's stars, and every star and galaxy is drawn with it, while the coadd carries the model alone, as on the sky. `star_light=False` turns it off.
- **Position errors.** Each `r` chip and each `g` and `z` coadd sits off its WCS by a random shift, as real ones do: 6 mas rms per axis in `r`, 9 in `g`, and 28 in `z`. In `u` and `i` the donor's PSF carries its own offset. `position_errors={}` turns this off.
- **The `r` coadd** is SWarp's of the drawn exposures, cosmic rays included, less SWarp's own map of the sky.
- **Dead pixels** of the `r` exposures are those of the real exposure, and hold 0 ADU as on the sky. The coadds have gaps where the donor does.
- **Dust.** Galaxies are dimmed and reddened by the dust around the donor in SFD's map, moved to the drawn tiles. ShapePipe reads the same map. Stars keep the colors that Gaia observes.

## Validation

![Color errors of isolated galaxies, color errors of galaxies with a neighbor, and galaxies that change photometric bin between the shears](../figures/bands_photometry.png)

*One tile through ShapePipe's photometry, against its truth.*

- **Photometry.** Median colors of isolated galaxies are right to 0.005 mag down to $r = 23$ (0.02 mag in $u - r$) and to about 0.1 mag at $r$ = 24 to 25. A neighbor within 1.5″ pulls a galaxy's $g - i$ toward its own by 0.2 to 0.4 mag. Total fluxes are 2% to 3% low for small disks and lower for faint and extended galaxies, by about the same share in each band.
- **Noise and PSF** of the coadds match the donor's on 16 tiles to 1.1% in sky scatter, 0.9% in correlated noise, and 0.2% in PSF FWHM (medians per band).
- **Light beyond the PSF model** in `g` and `z`, measured on the stars of four drawn tiles: 1.4% to 2.5% of a star's flux, within 0.05% of the donor's.
- **Colors against 50 real tiles.** Medians agree to 0.05 mag for $r$ = 22 to 25 (0.09 mag in $g - r$ at the faint end). Galaxies at $r$ = 19 to 21 are too blue, by 0.26 mag in $u - r$ and 0.12 mag in $g - r$.
- **Shapes against real tiles.** Where S/N is above 50, adding `z` to the fit changes the size $T$ by a factor 0.965, against 0.994 on the sky and 1.003 with one component. It adds 4.5 ± 2.0% shear information, against 4.7 ± 1.2%.
- **Close neighbors and blends against 8 real tiles.** Enabling blind Euclid Q1 companions (`placement_scale = 0.75`) cuts the matched-(size, S/N) shear-response excess from +2.04 ± 0.48% to +1.17 ± 0.57% (`r`-only from +1.34% to +0.13%, `r+g+z` from +2.14% to +1.25%), leaves isolated S/N > 50 galaxies unchanged (+1.00% to +1.05%), and cuts the S/N > 50 `d_nn < 2″` response excess from +8.50% to +4.68% (reducing the `R < 0.3` tail deficit from −2.85 to −0.77 ± 2.05 percentage points). On these 8 tiles—which fluctuate +5.6% high in total counts versus +1.8% on 100 pairs—weighted `d_nn < 2″` moves from −9.94% to +7.98 ± 2.08% (unweighted +4.84 ± 1.78%), weighted Tractor blends (`N_blend > 1`) move from −9.44% to +6.65 ± 3.40%, and `FRACFLUX_r > 0.1` moves from −18.7% to −4.5 ± 7.8%. Pairs around `r` = 22 to 23 hosts overshoot by +22.6 ± 5.4%, while bright `r` = 18 to 21 hosts remain −32.9 ± 17.2% low because the Euclid Q1 companion model clamps host magnitude at `r = 22`.
- **Color of the PSF.** The size of held-out simulated stars follows color as ShapePipe models it, to a residual slope of 0.08 ± 0.10 out of 1.9.

`validation/leakage_sims/photometry_check.py` makes the figure; `validation/leakage_sims/README.md` says how to make the tables that the function reads.
What photometric bins do to the shear on such tiles is in `validation/photometric_bins/README.md`.

## Limitations

- The PSF in `u` and `i` is the same for all colors, and bright Gaia stars are achromatic in `r`. A galaxy's bulge and disk share one PSF.
- In `u` and `i` the PSF varies smoothly over the tile, while a real one jumps where a visit ends.
- Bulge and disk share their center in all bands, and galaxies have no clumps.
- The donor's unusable pixels keep their places, so they don't follow the simulated bright stars.
