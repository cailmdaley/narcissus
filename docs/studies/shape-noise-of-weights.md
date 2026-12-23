# The shape noise of a weighted sample

If you weight galaxies on what a survey measured, such as signal-to-noise, size, or shape error, you also select on shape: a galaxy that comes out rounder comes out with a different size and shape error.
[`transfer`](../tools/transfer.md) models this by drawing each ellipticity given the true and the measured quantities.
We checked it against ShapePipe (metacalibration with ngmix) on simulated UNIONS tiles.
On tiles held out of the fit, it predicts the shape noise of five weightings within 1.9%.
A weight optimized through it carries as much shear information, within 0.4%, as one optimized directly on sheared images.

![Mean squared ellipticity against measured quantities](../figures/shape_noise_of_weights.png)
*Shape variance per component of 200,000 simulated objects on test tiles. An emulator whose shape layer sees only true properties (dashed) misses the trends with size and shape error; with the measured quantities as inputs (solid), and in the catalogs it draws (dotted), it follows ShapePipe.*

## Setup

The training, validation, and test tiles come from separate parts of the sky and hold 1.2 million, 200,000, and 200,000 objects.
Each object has its true properties and what ShapePipe measured on the unsheared image and on images sheared by ±0.01.
The shear information of a weighted sample is $n_\mathrm{eff}\,(R/\sigma_e)^2$, with effective number $n_\mathrm{eff}$, shear response $R$, and shape noise $\sigma_e$ per component.
Weights are $\exp$ of a quadratic in the logarithms of the measured quantities.

The three quantities lie close to a curved surface, and the distance from it tells how elliptical a galaxy is.
A Gaussian mixture blurs that surface, so we model the shape error by its excess over a fixed cubic in the other two.

## Results

Predictions on the test tiles, for weights optimized through the emulator.
The errors are by tile; neighboring tiles are correlated, so the real ones are 2 to 3 times larger:

| Weight on | Quantity | ShapePipe | Emulator |
|---|---|---:|---:|
| signal-to-noise, size | $\sigma_e$ | 0.2277 ± 0.0005 | 0.2301 (+1.1%) |
| | $R$ | 0.755 ± 0.004 | 0.743 (−1.5%) |
| | $n_\mathrm{eff}$ fraction | 0.511 ± 0.003 | 0.517 (+1.2%) |
| signal-to-noise, size, shape error | $\sigma_e$ | 0.1923 ± 0.0005 | 0.1947 (+1.2%) |
| | $R$ | 0.694 ± 0.004 | 0.682 (−1.7%) |
| | $n_\mathrm{eff}$ fraction | 0.452 ± 0.005 | 0.463 (+2.5%) |

The information itself comes out 3% to 5% low on these tiles, and within 2.4% on the validation tiles.
One to two percent of that is a real bias, from a shape noise about 0.7% too high; the rest is scatter between parts of the sky.
Compare weights with the emulator, but quote their information from images.

Shear information measured on sheared images, against direct optimization of the same family.
The errors on the capped weight are by block of sky, the others by tile:

| Weight on | Validation | Test | Test, shape given true properties only |
|---|---:|---:|---:|
| signal-to-noise, size | −0.07 ± 0.01% | −0.08 ± 0.01% | −4.7 ± 0.1% |
| signal-to-noise, size, shape error | +0.18 ± 0.13% | −1.5 ± 1.6% | −20.4 ± 0.4% |
| the same, weights capped at 10 | +0.18 ± 0.19% | +0.20 ± 0.36% | |

Over all ten held-out blocks, the capped weight comes out at +0.19 ± 0.19%.

**Cap your weights.** One failed fit among 1.4 million test measurements, with $|e| = 0.98$, gets a weight of 47 where the median is 0.8, and carries 1.7% of the shape-noise sum.
A quadratic log-weight is free to grow where the training data hold no objects.
We chose the cap of 10, near the largest weight on the validation tiles, after seeing this object, so the capped test score isn't blind.
The cap belongs to the family of weights, not to the emulator: weights optimized directly on images run away on the same object.

## When to use the emulator

- **You have sheared images of the survey you are weighting:** optimize directly on them, and run the optimizer to convergence. It's as good, takes seconds, and needs no model.
- **You need hard cuts, other observing conditions, or mock catalogs:** use the emulator. The number of objects passing a cut has no useful gradient on images, and images describe only the conditions they were drawn with.

## Limitations

- At the real measured quantities, the shape variance is 5% to 10% low for galaxies smaller than half the PSF. They carry little weight.
- The simulations' truth tables hold no intrinsic ellipticity or true size, so the true properties explain only 2% of $|e|^2$ here.

## Reproduce these numbers

On a GPU, with the matched tables `emu_{train,val,test}.npz` in `DATA`:

```bash
S=validation/validate_transfer_shape_noise.py
python $S fit --data DATA --base detection.npz --model new.npz
python $S optimise --data DATA --model new.npz --like family.npz --rows 200000 --out weight.npz
python $S check --data DATA --model new.npz --split test --n-quad 6 --weights weight.npz
python $S figure --data DATA --model new.npz --split test --out docs/figures/shape_noise_of_weights.png
```

`--base` supplies the detection layer, and `--like` is a weight file that sets the measured quantities and their standardization.
