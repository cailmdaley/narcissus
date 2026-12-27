# Working in this repository

This is a shared toolbox for forward-modeling a survey: lightcone mocks, survey systematics, image simulation, source injection, and the transfer function between them. Cail Daley and Calum Murray both work here, mostly through agents.

## How we work

- **Push to `main` by default.** The loop is: make a change, run it against something real, look at the result, push to `main`, and let the next experiment catch what is wrong. Fast cycles of testing against reality beat waiting for pristine merges.
- **Use PRs and quick reviews only when they verify something.** Verification is good; theater is not. Splitting work into a PR for a focused check or minor review is fine, and nothing waits on Cail reading a PR before merging. Use a separate git worktree when several agents write at once, then rebase and push.
- **Nothing here is precious.** Rewrite, rename, or delete code that is in your way, including code the other person wrote. Git keeps the past.
- **Narcissus simulates; the pipelines measure.** Narcissus isn't run on real data. Real data enters only as a condition (PSFs, noise, masks, star counts) or as a target to tune the simulation against. Before you write code that measures something, such as shapes, photometry, a PSF model, a shear response, or a redshift distribution, look for it in ShapePipe and `sp_validation` and call it from there; if it is missing, add it there.
- **A tool is a plain function** with explicit inputs (including random keys or latents) and outputs. Write the simplest thing that works; skip configuration layers and defensive code.
- **Check against something real** before you rely on a tool: an existing code, an analytic result, or the data. Say in `docs/` what it was checked against and how well it agreed. That is the only quality bar.
- **Scientific decisions and `@sc` contracts live in `astra.yaml` and `analyses/*/astra.yaml`.** Membership test: a choice belongs in `decisions:` if a different defensible option would change simulated fields, power spectra, catalogues, images, measured responses, redshift distributions, or inferred posteriors (not internal plumbing). Before editing an `@sc`-tagged site, run `uv run --no-project --with pyyaml python -m tests.helpers.decisions <path>:<line>` and hold every decision and local contract it prints. When you change a pinned `Values:` literal, amend its ASTRA decision in the same change and run `tests/test_decisions.py` and `astra-tools validate` (see `.claude/skills/verify/SKILL.md`).
- **Studies live with their analysis.** Narcissus is a library for forward modeling. `validation/` checks and benchmarks it against oracles: another code, an analytic result, or a known truth recovered end to end. A study of a survey or an effect goes in the repository or notes of the analysis it serves; `main` doesn't keep every analysis we try. On your own branches, keep what you like.
- **Tests are useful, never required.** A failing or missing test does not block a push. When you write one, state a property that must hold for any input, not the value for one input.

## Conventions

- **Stage layout and contracts.** `docs/design.md` maps the forward-model stages under `src/narcissus/`, `src/narcissus/CONTRACTS` enforces stage import boundaries, and `validation/README.md` indexes validation and benchmark scripts. Put each new tool in its stage subpackage and export it from that subpackage's lazy `__init__.py`.
- **Docs and figures.** Write `README.md` and `docs/` to the [Google developer documentation style guide](https://developers.google.com/style) (second person, active voice, present tense, US spelling, serial commas, real actor as subject). Keep tool pages to 300–600 words with at most one figure, units, and the reproducing command. Style figures with `docs/assets/narcissus.mplstyle`, and update the design diagram by editing `docs/assets/design.toml` and running `docs/assets/make_design.py`, never the SVG.

Licence: MIT. Some dependencies are GPL (`ducc0` for the spherical harmonic transforms, and `healpy` in the `dev` extra): import them, never copy their code into the tree.
