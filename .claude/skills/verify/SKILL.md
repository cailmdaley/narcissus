---
name: verify
description: >
  Verify changes in `cailmdaley/narcissus` before committing or pushing:
  static record-integrity and `@sc` contract checks, `CONTRACTS` import
  boundaries, ASTRA 0.1 schema validation, `mkdocs build --strict`, and
  cluster test dispatch when touching scientific code.
---

# Verify `narcissus`

Run the fast static checks locally before every commit (zero JAX/ducc0
dependencies, <15 s total):

```bash
# 1. @sc tags, Values: pins, pytest decision markers, CONTRACTS import boundaries, and ASTRA CLI recipes
PYTHONPATH=src uv run --no-project --with pyyaml --with pytest \
  pytest -o addopts="" -v tests/test_decisions.py

# 2. ASTRA 0.1 schema and DAG validation
uvx --prerelease allow astra-tools@0.3.0rc5 validate

# 3. Documentation build (strict)
NO_MKDOCS_2_WARNING=1 uvx --with "mkdocs<2" --with mkdocs-material \
  --with "mkdocstrings[python]" --with pymdown-extensions --with ruff \
  mkdocs build --strict -d /tmp/narcissus-site
```

Before editing a site that carries `@sc` tags, inspect every decision and
local contract governing that line:

```bash
uv run --no-project --with pyyaml \
  python -m tests.helpers.decisions src/narcissus/fields/lensing.py:1140
```

When changing scientific code (not only docs or metadata), run the affected
unit tests and `tests/test_gradients.py` on a cluster allocation (never heavy
JAX runs on `lensing` or a login node):

```bash
sbatch --account=<account> validation/slurm/run_tests.sh tests/test_<module>.py tests/test_gradients.py
```

Say in the commit message or PR body how the change was verified (or `"not verified"`).
