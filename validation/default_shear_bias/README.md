# What a new ShapePipe default does to the shear bias

A fixed set of simulated UNIONS tiles, each drawn under four shears (±0.025 in each component) with the same galaxies and noise, and one command that measures it with any ShapePipe checkout and run config.
Two runs measure the same images, so the error of their difference is much smaller than the error of either.

```bash
. /n08data/cdaley/fixed-tiles/code/env.sh        # on Candide
python measure.py SET NEW --shapepipe CHECKOUT --config CONFIG.yaml --against ACCEPTED
```

`measure.py` submits one Slurm job per pair of tiles and shear, then the scoring job, which writes `SET/runs/NEW/score.txt`.
Repeat the command to resubmit failed jobs or to score again.
`CONFIG.yaml` holds ShapePipe settings only, for example `psf_model: psfex`; without it ShapePipe doesn't fit a PSF to simulated stars.

`score.py` prints m, c, the response, the number of galaxies, their mean S/N, the leakage on the PSF, and the shear information, for all galaxies, and m, c, response, and number in four bins of true redshift.

| Script | Does |
|---|---|
| `blocks.py SET` | Describes ten pairs of tiles in ten areas of the survey and ten star densities |
| `sbatch draw.sh SET CHECKOUT` | Draws them with a Narcissus checkout, whose commit goes to `SET/commits.txt` |
| `gaia.py SET` | Writes the simulated stars as the Gaia files ShapePipe's star selection and star masks read |
| `measure.py` | Runs ShapePipe, in new Slurm jobs or, with `--allocation JOBID`, on every core of one that exists |
| `score.py SET RUN [--against RUN2]` | Scores |
