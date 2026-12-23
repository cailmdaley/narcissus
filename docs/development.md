# Development

## Set up the environment

You need Python 3.12 or later.
On a machine with internet access:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # core plus the reference codes: GLASS, CAMB, healpy, pytest, matplotlib
pip install -e ".[theory]"         # cloelib power spectra
pip install -e ".[pixel,measure]"  # GalSim, astropy, fitsio, and sep for rendering, injection, and measurement
pip install -e ".[jax-galsim]"     # the optional differentiable renderer
pip install -e ".[emulators]"      # Equinox, Optax, and FlowJAX for transfer and population emulators
pip install -e ".[inference]"      # BlackJAX, Nautilus, FlowJAX, and Optax for sampling and NPE
```

Use `ducc0` 0.42.0 or later.
Every test and validation script turns on `jax_enable_x64`.
Turn it on in your own scripts too, and keep large data arrays in `float32` where precision allows.

**On Alliance clusters** (Narval, Nibi), compute nodes have no internet access, so install everything from the login node:

```bash
module load python/3.12.4 arrow
virtualenv --no-download .venv && source .venv/bin/activate
pip install --no-index --upgrade pip
pip install --no-index -e ".[dev,pixel,measure]"    # from the Alliance wheelhouse
```

If the wheelhouse lacks a package, install it from PyPI, also on the login node.

Three packages need extra steps on these clusters:

- **`cloelib`.** Its package metadata lists development tools that don't build on the cluster, so install it without dependencies. First install `hatchling` and `hatch-vcs` from the wheelhouse (`--no-index`), then `interpax`, `cosmopower-jax`, and `jaxkd` from PyPI, and then run `pip install --no-deps --no-build-isolation git+https://github.com/cailmdaley/cloelib.git@cmbx`. `cloelib` downloads its emulator weights (`.npz` files) on first use. Before you compute offline, run one `theory` call on the login node, or copy the weights into `cloelib/cosmology/emulator-data-jax/`.
- **HEALPix pixel weights.** The HEALPix transforms read the pixel-weight files that healpy distributes. Put the files in a directory, and set `HEALPY_DATAPATH` to it. The Slurm launchers default to `.healpy_data` in the repository root. `narcissus` also searches the astropy download cache.
- **JAX-GalSim.** Install GalSim 2.8.5 or later (the wheelhouse's 2.6.1 lacks `GalSimFFTSizeWarning`) and `equinox` 0.13.8 or later, both from PyPI. For JAX on a GPU, create a separate virtual environment with the wheelhouse's `jax` 0.10.2 and `jax_cuda12_plugin` 0.10.2, and run `module load cuda/12.6`.

## Run tests and scripts through Slurm

You can't run JAX compilation on the login nodes.
Submit every job from the repository root with your own account:

```bash
sbatch --account=<account> validation/slurm/run_tests.sh                       # the whole suite: 8 CPUs, 32G, 30 min
sbatch --account=<account> validation/slurm/run_tests.sh tests/test_sht.py     # or a subset
sbatch --account=<account> --cpus-per-task=8 --mem=32G --time=00:45:00 \
       validation/slurm/run.sh python validation/validate_theory.py               # any command
```

Both launchers load `python/3.12.4 arrow`, activate `VENV` (default `.venv`), put `src/` on `PYTHONPATH`, match the thread counts to the allocation, and log to `logs/`.
To override these defaults, pass `--export=ALL,VENV=<path>,HEALPY_DATAPATH=<path>`.
For a GPU, add `--gpus=a100_1g.5gb:1` and `MODULES="python/3.12.4 cuda/12.6"`, and use a GPU virtual environment.
pytest skips the tests that need real UNIONS data or SWarp when those aren't available.
[`validation/README.md`](https://github.com/cailmdaley/narcissus/blob/main/validation/README.md) lists every validation and benchmark script, and the page that reports its numbers.

## Add a tool

A tool is a plain function with explicit inputs (including random keys or latent arrays) and explicit outputs.
Don't add configuration layers or defensive code.

1. Write the tool as a module in the subpackage for its stage of the forward model ([package layout](design.md#package-layout)).
2. Add the module to that subpackage's `__init__.py`. The subpackage loads the module on first use, so the module's dependencies stay optional.
3. Check the tool against an established code, an analytic result, or data, and save the script that does the check as `validation/validate_<tool>.py`.
4. Write the tool's page in `docs/tools/` with the four parts that every tool page has: what the tool does, usage, validation, and limitations. Keep the page to 300 to 600 words and at most one figure.
5. Add the page to the list in [`docs/index.md`](index.md) and to the navigation in `mkdocs.yml`. mkdocs builds the API reference from the docstrings.

We welcome tests, but a failing or missing test never blocks a push.

## Build the documentation

```bash
pip install -e ".[docs]"
mkdocs build --strict    # or: mkdocs serve
```

mkdocs reads the docstrings without importing the package, so you don't need the package's dependencies to build the documentation.

## Figures

Use the repository style for every figure:

```python
import matplotlib.pyplot as plt
plt.style.use("docs/assets/narcissus.mplstyle")
```

Let each series take the style's color order (`C0` to `C5`: teal, orange, indigo, saffron, plum, and green) instead of choosing colors, and don't set fonts or sizes in the script.
Save figures in `docs/figures/` and the numbers behind them in `validation/results/`, so that you can redraw a figure without rerunning the computation.

Two scripts draw the images in `docs/assets/`:

```bash
python docs/assets/make_header.py   # header.svg
python docs/assets/make_design.py   # design.svg, the diagram of objects and operators
```

`make_design.py` reads the objects, operators, conditioning objects, and closure pairs from `docs/assets/design.toml`, and Graphviz places them, so you never edit a coordinate.
To change the diagram, edit `design.toml` and run the script again.
The script needs Graphviz's `dot` on your path (`apt install graphviz` or `brew install graphviz`).
On a host without root access, install a user-local copy with `micromamba` (including `librsvg` if you want `rsvg-convert` to inspect a PNG rendering):

```bash
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C ~/.local/bin --strip-components=1 bin/micromamba
micromamba create -y -r ~/.local/share/micromamba -n graphviz -c conda-forge graphviz librsvg
PATH="$HOME/.local/share/micromamba/envs/graphviz/bin:$PATH" python docs/assets/make_design.py
```
