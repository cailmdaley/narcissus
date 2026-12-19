# Review guidelines

## Always important
- **Silent physics, unit, and sign bugs**: spin-2 sign conventions, `Mpc` vs `Mpc/h`, `arcmin` vs `rad`, normalization factors in spectra/fields/lensing/shear response, and PRNG key reuse or correlation.
- **Gradient and differentiability correctness**: stop-gradients, non-differentiable ops, custom VJP/adjoint bugs, or NaN gradients on valid inputs in JAX paths.
- **ASTRA `@sc` decision-contract drift**: changing scientific defaults or pinned `Values:` literals without updating `astra.yaml` / `analyses/*/astra.yaml`, or violating `src/narcissus/CONTRACTS` stage import boundaries.
- **Synthetic-vs-real validation shortcuts**: claiming validation from toy/self-consistent checks when an external code, analytic limit, or survey data check is expected, or omitting units and reproducing commands from `docs/`.

## How to report findings
- Cite exact `file:line` evidence and state the physical, numerical, or contract failure mode.
- When the same bug or pattern repeats across modules, call out the pattern once with all locations rather than repeating separate comments.
- Skip lockfiles, generated figures/artifacts, and formatting-only style nits.
- Cap minor/style nits at 5 per review; prioritize physical correctness, gradient integrity, and decision-record accuracy.
