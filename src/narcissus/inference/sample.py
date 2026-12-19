"""One sampling adapter over BlackJAX NUTS, BlackJAX MCLMC, and Nautilus."""

from __future__ import annotations

from collections.abc import Callable
import inspect
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Float, PRNGKeyArray

from .transforms import _flatten_bounds


def _mcmc_diagnostics(samples: Any) -> dict[str, Any]:
    import blackjax

    rhat_fn = jax.jit(blackjax.diagnostics.rhat)
    ess_fn = jax.jit(blackjax.diagnostics.ess_bulk)
    return {
        "rhat": jax.tree.map(rhat_fn, samples),
        "ess": jax.tree.map(ess_fn, samples),
    }


def _sample_nuts(
    log_density: Callable[[Any], Float[Array, ""]],
    init: Any,
    key: PRNGKeyArray,
    num_warmup: int,
    num_samples: int,
    num_chains: int,
    **kwargs: Any,
) -> tuple[Any, dict[str, Any]]:
    allowed = {
        "is_mass_matrix_diagonal",
        "initial_inverse_mass_matrix",
        "initial_step_size",
        "target_acceptance_rate",
    }
    unknown = sorted(set(kwargs) - allowed)
    if unknown:
        raise TypeError(f"Unexpected keyword argument(s) for method='nuts': {', '.join(unknown)}")
    adapt_kwargs = {k: kwargs[k] for k in allowed if k in kwargs}

    import blackjax

    def run_chain(chain_key: PRNGKeyArray):
        k_warm, k_samp = jax.random.split(chain_key)
        adapt = blackjax.window_adaptation(blackjax.nuts, log_density, **adapt_kwargs)
        (state, params), _ = adapt.run(k_warm, init, num_steps=num_warmup)
        step_fn = blackjax.nuts(log_density, **params).step

        def one_step(st, rk):
            st, info = step_fn(rk, st)
            return st, (st.position, info.is_divergent, info.acceptance_rate)

        _, (draws, divs, acc) = jax.lax.scan(one_step, state, jax.random.split(k_samp, num_samples))
        return draws, divs, acc

    samples, divs, acc = jax.jit(jax.vmap(run_chain))(jax.random.split(key, num_chains))
    diag = _mcmc_diagnostics(samples)
    diag["divergences"] = int(jnp.sum(divs))
    diag["acceptance_rate"] = float(jnp.mean(acc))
    return samples, diag


def _sample_mclmc(
    log_density: Callable[[Any], Float[Array, ""]],
    init: Any,
    key: PRNGKeyArray,
    num_warmup: int,
    num_samples: int,
    num_chains: int,
    **kwargs: Any,
) -> tuple[Any, dict[str, Any]]:
    import blackjax

    diagonal_preconditioning = kwargs.pop("diagonal_preconditioning", True)
    desired_energy_var = kwargs.pop("desired_energy_var", 5e-4)
    build_sig = inspect.signature(blackjax.mcmc.mclmc.build_kernel)
    kernel = (
        blackjax.mcmc.mclmc.build_kernel(desired_energy_var=desired_energy_var)
        if "desired_energy_var" in build_sig.parameters
        else blackjax.mcmc.mclmc.build_kernel()
    )

    def run_chain(chain_key: PRNGKeyArray):
        k_init, k_tune, k_samp = jax.random.split(chain_key, 3)
        state = blackjax.mclmc.init(init, log_density, k_init)
        state, params, _ = blackjax.mclmc_find_L_and_step_size(
            mclmc_kernel=kernel,
            num_steps=num_warmup,
            state=state,
            rng_key=k_tune,
            logdensity_fn=log_density,
            frac_tune1=0.4,
            frac_tune2=0.4,
            frac_tune3=0.2,
            desired_energy_var=desired_energy_var,
            diagonal_preconditioning=diagonal_preconditioning,
            **kwargs,
        )
        step_fn = blackjax.mclmc(
            log_density,
            L=params.L,
            step_size=params.step_size,
            inverse_mass_matrix=params.inverse_mass_matrix,
        ).step

        def one_step(st, rk):
            st, _ = step_fn(rk, st)
            return st, st.position

        _, draws = jax.lax.scan(one_step, state, jax.random.split(k_samp, num_samples))
        return draws, params.step_size, params.L

    samples, step_sizes, lengths = jax.jit(jax.vmap(run_chain))(jax.random.split(key, num_chains))
    diag = _mcmc_diagnostics(samples)
    diag["step_size"] = step_sizes
    diag["L"] = lengths
    return samples, diag


def _sample_nautilus(
    log_density: Callable[[Any], Float[Array, ""]],
    init: Any,
    key: PRNGKeyArray,
    num_samples: int,
    num_chains: int,
    **kwargs: Any,
) -> tuple[Any, dict[str, Any]]:
    dtype = jnp.asarray(0.0).dtype
    x0_j, unravel = ravel_pytree(init)
    x0 = np.asarray(x0_j, dtype=np.float64)
    dim = int(x0.size)

    bounds = kwargs.pop("bounds", None)
    prior_scale = float(kwargs.pop("prior_scale", 5.0))
    n_live = int(kwargs.pop("n_live", 500))
    n_eff = int(kwargs.pop("n_eff", max(num_chains * num_samples, 2000)))

    if bounds is not None:
        lo_j, hi_j = _flatten_bounds(bounds, init, dtype)
        lo, hi = np.asarray(lo_j, dtype=np.float64), np.asarray(hi_j, dtype=np.float64)
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(hi > lo)):
            raise ValueError("Nautilus `bounds` must specify finite `low < high` for every parameter.")
        log_vol = float(np.sum(np.log(hi - lo)))
        prior_fn = lambda u: lo + (hi - lo) * u
        log_q_fn = lambda x: -log_vol
    else:
        prior_fn = lambda u: x0 + prior_scale * np.tan(np.pi * (np.clip(u, 1e-12, 1.0 - 1e-12) - 0.5))
        log_q_fn = lambda x: np.sum(
            -np.log(np.pi * prior_scale) - np.log1p(((x - x0) / prior_scale) ** 2), axis=-1
        )

    import blackjax
    import nautilus

    batch_ld = jax.jit(jax.vmap(lambda v: log_density(unravel(v))))
    like_fn = lambda x: np.asarray(batch_ld(jnp.asarray(x, dtype=dtype)), dtype=np.float64) - log_q_fn(x)

    k_seed, k_draw = jax.random.split(key)
    seed = int(jax.random.bits(k_seed, dtype=jnp.uint32))
    sampler = nautilus.Sampler(prior_fn, like_fn, n_dim=dim, n_live=n_live, vectorized=True, seed=seed, **kwargs)
    sampler.run(verbose=False, n_eff=n_eff)

    pts, log_w, _ = sampler.posterior()
    idx = jax.random.categorical(k_draw, jnp.asarray(log_w), shape=(num_chains, num_samples))
    flat_draws = jnp.asarray(pts, dtype=dtype)[idx]
    batched = jax.vmap(unravel)(flat_draws.reshape(-1, dim))
    samples = jax.tree.map(lambda a: a.reshape(num_chains, num_samples, *a.shape[1:]), batched)

    rhat_fn = jax.jit(blackjax.diagnostics.rhat)
    diag = {
        "log_z": float(sampler.log_z),
        "ess": float(sampler.n_eff),
        "rhat": jax.tree.map(rhat_fn, samples),
    }
    return samples, diag


# @sc [decision:end_to_end_studies.inference_sampler]
def sample(
    log_density: Callable[[Any], Float[Array, ""]],
    init: Any,
    key: PRNGKeyArray,
    *,
    method: Literal["nuts", "mclmc", "nautilus"] = "nuts",
    num_warmup: int = 500,
    num_samples: int = 1000,
    num_chains: int = 4,
    **kwargs: Any,
) -> tuple[Any, dict[str, Any]]:
    """Draw posterior samples from ``log_density(position) -> scalar``.

    Parameters
    ----------
    log_density
        Unnormalized target log density accepting a pytree matching ``init``.
    init
        Initial position pytree (array, dict, or nested pytree).
    key
        JAX PRNG key.
    method
        ``"nuts"`` (BlackJAX window adaptation and NUTS), ``"mclmc"`` (BlackJAX
        microcanonical Langevin with its tuner, for high-dimensional latents), or
        ``"nautilus"`` (gradient-free nested sampling with evidence).
    num_warmup
        Warmup or tuning steps per chain (unused by ``"nautilus"``).
    num_samples
        Posterior draws returned per chain.
    num_chains
        Number of chains; returned leaves have leading shape ``(num_chains, num_samples)``.
    **kwargs
        Forwarded to the chosen backend (for example ``is_mass_matrix_diagonal`` for NUTS,
        ``diagonal_preconditioning`` or ``desired_energy_var`` for MCLMC, or ``bounds`` /
        ``n_live`` for Nautilus). For high-dimensional curved posteriors (e.g. field-level
        models with ``d >= 10^3``), pass a tight ``desired_energy_var`` (such as ``1e-7`` to
        ``1e-6`` so ``d * desired_energy_var << 1e-2``) to suppress unadjusted symplectic
        shadow-Hamiltonian bias on amplitude parameters.

    Returns
    -------
    samples
        Pytree with the same structure as ``init`` and leading ``(num_chains, num_samples)`` axes.
    diagnostics
        Dictionary containing ``rhat`` and ``ess`` plus method-specific diagnostics
        (``divergences`` and ``acceptance_rate`` for NUTS; ``step_size`` and ``L`` for MCLMC;
        ``log_z`` for Nautilus).
    """
    dtype = jnp.asarray(0.0).dtype
    init_tree = jax.tree.map(lambda v: jnp.asarray(v, dtype=dtype), init)

    if method == "nuts":
        return _sample_nuts(log_density, init_tree, key, num_warmup, num_samples, num_chains, **kwargs)
    if method == "mclmc":
        return _sample_mclmc(log_density, init_tree, key, num_warmup, num_samples, num_chains, **kwargs)
    if method == "nautilus":
        return _sample_nautilus(log_density, init_tree, key, num_samples, num_chains, **kwargs)
    raise ValueError(f"Unknown method {method!r}; expected 'nuts', 'mclmc', or 'nautilus'.")
