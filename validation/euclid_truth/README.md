# Euclid images as the truth for UNIONS

These scripts carry galaxies from their Euclid DR1 deep VIS images to UNIONS pixels with `narcissus.images.cutouts`, and compare the result with the UNIONS r image of the same sky.
Run them from the repository root, in this order. They write to `logs/`.

1. `fetch.py` downloads 3 GB of public data to `~/data/public/euclid`.
2. `cfis_psf.py` builds a PSF from the UNIONS stars and compares it with the stamps that Euclid ships.
3. `predict_cfis.py OUT LIMIT PSF VIS_PSF KNOWN` predicts each object's UNIONS image and solves for the PSF error. `KNOWN` replaces the data by simulations with that error. Read the tables with `read_psf_errors.py`.
4. `paired_shapes.py OUT N` draws each galaxy from its image and from smooth models, and measures all of them with ngmix. Read the table with `read_paired.py`. Noiseless images must be measured with `fixnoise=False`.
5. `figures.py FOLDER` draws the figures.

`SERSIC_ANGLE` in Euclid's catalog is a position angle, North through East.
