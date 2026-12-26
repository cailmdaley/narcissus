# What a new ShapePipe default does to the shear bias

A fixed set of simulated UNIONS tiles, each drawn under four shears (±0.025 in each component) with the same galaxies and noise, and one command that measures it with any ShapePipe checkout and run config.
Two runs measure the same images, so galaxies and noise that both keep cancel in their difference.
How much that helps depends on the change. On 20 tiles, a change of the PSF model and the detection together is known to about 2 × 10⁻³ in m, little better than either run (2.8 × 10⁻³), because the runs keep slightly different objects near the cuts. Where both find the same objects, two tiles gave 0.6 × 10⁻³.

```bash
. /n08data/cdaley/fixed-tiles/code/env-now.sh        # on Candide
python measure.py SET NEW --shapepipe CHECKOUT --config CONFIG.yaml --against ACCEPTED
```

`measure.py` submits one Slurm job per pair of tiles and shear, then the scoring job, which writes `SET/runs/NEW/score.txt`.
Repeat the command to resubmit failed jobs or to score again.
`CONFIG.yaml` holds ShapePipe settings only, for example `psf_model: fitted`; without it ShapePipe doesn't fit a PSF to simulated stars.
`SET/edge_r_alone.yaml` and `SET/edge_five_band.yaml` are the settings of ShapePipe's `edge`, with shapes from r alone and from r and z.
In its paths, `{pair}` and `{shear}` stand for the pair of tiles and the shear of each job. `SET/five_band.yaml` uses them for the other bands' images.
`--sbatch "--cpus-per-task=8 --mem=60G"` changes what each job asks for.

`score.py` prints m, c, both responses (`response, across` = R_across / (1 + g²) used by m, and `response, 4-sim mean` used by `m, one response`), the number of galaxies, their mean S/N, the leakage on the PSF, and the shear information, for all galaxies, and m, c, responses, and number in four bins of true magnitude, or of true redshift with `--by redshift`, of each image's own r-band S/N with `--by snr` (`NGMIX_SNR_R` where z was fitted), or with `--by depth` in the shallower and deeper half of the tiles' area by r depth (1.25 log10 of the summed 1/rms² of the CCDs over each row), each half also by true redshift.
Each table shows delete-one-pair jackknife errors beside delete-one-5'-cell jackknife errors in parentheses, and cuts every tile to its own 0.5° × 0.5° cell in RA and Dec.
When comparing two runs (`--against`), every table not split by S/N also prints `m (13 S/N cuts)` beside `m`: the mean over thirteen lower S/N cuts spaced by 1% from 0.94 to 1.06 times that table's lower S/N cut (6.58 to 7.42 for the survey cuts, 9.4 to 10.6 for `S/N > 10`), alongside its paired difference and jackknife errors.

| Script | Does |
|---|---|
| `blocks.py SET` | Describes ten pairs of tiles in ten areas of the survey and ten star densities |
| `sbatch draw.sh SET CHECKOUT` | Draws them with a Narcissus checkout, whose commit goes to `SET/commits.txt` |
| `gaia.py SET` | Writes the simulated stars as the Gaia files ShapePipe's star selection and star masks read |
| `measure.py` | Runs ShapePipe, in new Slurm jobs or, with `--allocation JOBID`, on every core of one that exists |
| `hsc_psf.py DRAWN DONOR OUT` | Copies a Subaru `g` or `z` coadd from `draw_coadd.py` and adds the rotated PSF archive of the real donor coadd, which ShapePipe's joint fits read |
| `score.py SET RUN [--against RUN2] [--by magnitude\|redshift\|snr\|depth] [--tiles ...] [--json PATH]` | Scores |
| `matched.py SET NEW OLD` | Splits a difference into the objects both runs keep and those only one keeps; the first part has about half the error |
| `by_pair.py SET RUN [RUN2 ...]` | m of every pair of tiles, and the error their scatter gives, which holds what a whole tile has in common |
| `psf_only.sbatch` | Runs `psf_only.py` on every exposure: what the PSFs that two runs fitted do to noiseless galaxies, in each shear component, to 0.2 × 10⁻³; `psf_only_summary.py` prints it |

To compare with a run of another set, such as one drawn with another kernel, give its full path: `score.py SET RUN --against /path/to/set/runs/RUN2`.

## Results

m in units of 10⁻³, new minus old, with the survey's cuts and weights.

| Change | Tiles | Difference |
|---|---|---|
| Galaxies found once on the tile, instead of on every metacalibrated image | 4 | −14.6 ± 3.5 (220 other tiles: −16.2 ± 0.7) |
| Pixel PSF and new detection (ShapePipe `895dcdd22`), instead of `707b786aa` | 20 | +3.0 ± 2.0; the PSFs alone, on noiseless galaxies, +2.3 ± 0.2 |
| Five-band configuration (`9adf1508a`: z in the shape fit, detection on the whole sky), instead of `895dcdd22` | 20 | −2.2 ± 3.6 (± 5.1 from the scatter of the ten pairs), of which −3.5 is a fault of that commit, repaired in `73a766c79`. Its own m: −1.2 ± 2.6 (± 3.3). Objects both keep −10.8 ± 2.5, the others +8.6 ± 2.7 |
| ShapePipe's own detection and star measurements (`9be5ac5f8`, r alone), instead of SExtractor's (`fb82ba09c`) | 20 | −1.7 ± 1.4 (± 1.5 from the pairs). Its own m: +2.8 ± 2.7. Objects both keep +0.3 ± 0.6 |
| z in the shape fit, instead of r alone (both `9be5ac5f8`) | 20 | −0.9 ± 2.8 (± 3.4 from the pairs). Its own m: +1.9 ± 2.6 (± 3.6). Objects both keep +0.6 ± 2.1. The shear information grows by 17% |
| ShapePipe `edge` `b680935ff`, instead of `survey-1` (`7892c6d99`), on the set with bright stars and dust (`fixed-tiles-v2`), r and z | 20 | −1.1 ± 1.0. Its own m: −1.0 ± 2.5 (`survey-1`: +0.1 ± 2.5). Objects both keep −1.2 ± 0.4 |
| The same two versions, r alone | 20 | −2.2 ± 1.3. Its own m: −1.4 ± 2.9 (`survey-1`: +0.8 ± 2.9). Objects both keep −1.4 ± 0.5 |

Trust the split into objects that both runs keep most where the two runs add the same noise to cancel the shear of the pixel noise, as in the last two rows.
In the five-band row above them they don't, and its −10.8 on the same objects did not come back when z was tested at one commit.
