import jax
import jax.numpy as jnp


def nb_sample(total_count, logits, key, _shape = None):
    total_count, logits = jax.numpy.broadcast_arrays(total_count, logits)
    if _shape is None:
        _shape = total_count.shape
    key1, key2 = jax.random.split(key)
    sample = jax.random.poisson(
        key1,
        jax.random.gamma(key2, total_count, shape = _shape) / jnp.exp(-logits),
    )
    return sample


def nb_log_prob(value, total_count, logits):
    x = total_count * jax.nn.log_sigmoid(-logits)
    b = jax.nn.log_sigmoid(logits)
    c = jax.lax.lgamma(total_count)

    log_unnormalized_prob = x + value * b
    log_normalization = (
        -jax.lax.lgamma(total_count + value) + jax.lax.lgamma(1.0 + value) + c
    )

    return log_unnormalized_prob - log_normalization

def nb_mean(total_count, logits, _shape = None):
    if _shape is None:
        _shape = total_count.shape
    return total_count.broadcast_to(_shape) * jax.numpy.exp(logits).broadcast_to(_shape)

def transform_parameters(mu, dispersion, eps = 0.):
    # avoids NaNs induced in gradients when mu is very low
    # dispersion = jax.numpy.clip(dispersion, 1e-8, 20.0)

    logits = jnp.log(mu + eps) - jnp.log(1 / dispersion + eps)

    total_count = 1 / dispersion

    return total_count, logits