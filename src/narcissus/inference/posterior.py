"""Neural posterior estimation with FlowJAX and Optax, plus coverage checks."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray


class Posterior(eqx.Module):
    """Fitted conditional normalizing flow ``q(theta | d)`` with standardized inputs."""

    flow: Any
    theta_mean: Float[Array, "p"]
    theta_std: Float[Array, "p"]
    d_mean: Float[Array, "m"]
    d_std: Float[Array, "m"]
    losses: dict[str, list[float]] = eqx.field(static=True)

    def sample(
        self,
        key: PRNGKeyArray,
        d: Float[ArrayLike, "... m"],
        sample_shape: tuple[int, ...] = (),
    ) -> Float[Array, "... p"]:
        """Draw samples from ``q(theta | d)``."""
        d_norm = (jnp.asarray(d) - self.d_mean) / self.d_std
        z = self.flow.sample(key, sample_shape=sample_shape, condition=d_norm)
        return z * self.theta_std + self.theta_mean

    def log_prob(
        self,
        theta: Float[ArrayLike, "... p"],
        d: Float[ArrayLike, "... m"],
    ) -> Float[Array, "..."]:
        """Evaluate ``log q(theta | d)`` including the standardization Jacobian."""
        theta_norm = (jnp.asarray(theta) - self.theta_mean) / self.theta_std
        d_norm = (jnp.asarray(d) - self.d_mean) / self.d_std
        return self.flow.log_prob(theta_norm, condition=d_norm) - jnp.sum(jnp.log(self.theta_std))


# @sc [decision:end_to_end_studies.inference_sampler]
def fit_posterior(
    theta: Float[ArrayLike, "n p"],
    d: Float[ArrayLike, "n m"],
    key: PRNGKeyArray,
    *,
    flow_layers: int = 4,
    nn_width: int = 64,
    nn_depth: int = 1,
    learning_rate: float = 1e-3,
    max_epochs: int = 100,
    max_patience: int = 10,
    batch_size: int = 256,
    val_prop: float = 0.1,
    show_progress: bool = False,
) -> Posterior:
    """Train a conditional masked autoregressive flow ``q(theta | d)`` on simulated pairs.

    Parameters
    ----------
    theta
        Simulated parameters of shape ``(n, p)``.
    d
        Simulated data vectors of shape ``(n, m)``.
    key
        JAX PRNG key.
    flow_layers, nn_width, nn_depth
        Architecture of the conditional masked autoregressive flow.
    learning_rate, max_epochs, max_patience, batch_size, val_prop
        Optax Adam and early-stopping training hyperparameters.
    show_progress
        Whether to show FlowJAX's training progress bar.

    Returns
    -------
    Posterior
        Fitted conditional flow exposing ``sample(key, d, sample_shape)`` and
        ``log_prob(theta, d)``.
    """
    import optax
    from flowjax.distributions import StandardNormal
    from flowjax.flows import masked_autoregressive_flow
    from flowjax.train import fit_to_data

    theta_a = jnp.asarray(theta)
    d_a = jnp.asarray(d)
    theta_mean = jnp.mean(theta_a, axis=0)
    theta_std = jnp.maximum(jnp.std(theta_a, axis=0), 1e-8)
    d_mean = jnp.mean(d_a, axis=0)
    d_std = jnp.maximum(jnp.std(d_a, axis=0), 1e-8)

    theta_norm = (theta_a - theta_mean) / theta_std
    d_norm = (d_a - d_mean) / d_std

    k_flow, k_train = jax.random.split(key)
    flow = masked_autoregressive_flow(
        k_flow,
        base_dist=StandardNormal((theta_a.shape[-1],)),
        cond_dim=d_a.shape[-1],
        flow_layers=flow_layers,
        nn_width=nn_width,
        nn_depth=nn_depth,
    )
    flow, losses = fit_to_data(
        k_train,
        flow,
        (theta_norm, d_norm),
        optimizer=optax.adam(learning_rate),
        max_epochs=max_epochs,
        max_patience=max_patience,
        batch_size=batch_size,
        val_prop=val_prop,
        show_progress=show_progress,
    )
    return Posterior(
        flow=flow,
        theta_mean=theta_mean,
        theta_std=theta_std,
        d_mean=d_mean,
        d_std=d_std,
        losses={k: [float(v) for v in vs] for k, vs in losses.items()},
    )


def coverage(
    posterior: Posterior,
    theta_test: Float[ArrayLike, "n p"],
    d_test: Float[ArrayLike, "n m"],
    key: PRNGKeyArray,
    *,
    num_samples: int = 256,
    num_levels: int = 51,
) -> dict[str, Float[Array, "..."]]:
    """Compute marginal rank statistics and the HPD expected-coverage curve on held-out pairs.

    Parameters
    ----------
    posterior
        Fitted posterior exposing ``sample(key, d, sample_shape)`` and ``log_prob(theta, d)``.
    theta_test
        True parameters of shape ``(n, p)`` drawn from the prior.
    d_test
        Simulated observations of shape ``(n, m)`` paired with ``theta_test``.
    key
        JAX PRNG key.
    num_samples
        Posterior draws per test case used to estimate ranks and HPD credibility levels.
    num_levels
        Number of nominal credibility levels on ``[0, 1]``.

    Returns
    -------
    dict
        ``ranks`` of shape ``(n, p)`` (marginal PIT ranks in ``[0, 1]``),
        ``hpd_levels`` of shape ``(n,)`` (empirical HPD credibility level of each truth),
        ``nominal`` of shape ``(num_levels,)``, and ``empirical`` of shape ``(num_levels,)``.
    """
    theta_a = jnp.asarray(theta_test)
    d_a = jnp.asarray(d_test)
    keys = jax.random.split(key, theta_a.shape[0])

    @jax.jit
    def _one(k: PRNGKeyArray, th: Float[Array, "p"], obs: Float[Array, "m"]):
        draws = posterior.sample(k, obs, sample_shape=(num_samples,))
        ranks = jnp.mean(draws < th[None, :], axis=0)
        lp_true = posterior.log_prob(th, obs)
        lp_draws = jax.vmap(lambda s: posterior.log_prob(s, obs))(draws)
        hpd_level = jnp.mean(lp_draws > lp_true)
        return ranks, hpd_level

    ranks, hpd_levels = jax.vmap(_one)(keys, theta_a, d_a)
    nominal = jnp.linspace(0.0, 1.0, num_levels)
    empirical = jnp.mean(hpd_levels[:, None] <= nominal[None, :], axis=0)
    return {
        "ranks": ranks,
        "hpd_levels": hpd_levels,
        "nominal": nominal,
        "empirical": empirical,
    }
