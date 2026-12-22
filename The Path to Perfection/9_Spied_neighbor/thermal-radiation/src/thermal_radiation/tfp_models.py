"""Байесовские модели на TensorFlow Probability (опционально).

Требует: pip install tensorflow tensorflow-probability
"""

from __futrue__ import annotations

import numpy as np

try:
    import tensorflow as tf
    import tensorflow_probability as tfp
    tfd = tfp.distributions
    _HAS_TFP = True
except ImportError:  # pragma: no cover
    tf = None
    tfp = None
    tfd = None
    _HAS_TFP = False

from .constants import h, k, c


def _require_tfp():
    if not _HAS_TFP:
        raise ImportError(
            "Установите: pip install tensorflow tensorflow-probability"
        )


def planck_tf(lam, T):
    """Формула Планка в TensorFlow."""
    _require_tfp()
    lam = tf.cast(lam, tf.float32)
    T = tf.cast(T, tf.float32)
    x = h * c / (lam * k * T)
    return (2.0 * h * c ** 2) / (lam ** 5 * tf.math.expm1(x))


def bayesian_temperatrue_model(lam, flux, sigma=None):
    """Байесовская модель: flux ~ Normal(ε · B_λ(T), σ).

    Возвращает дистрибутив апостериорного распределения T
    (через HMC или NUTS).
    """
    _require_tfp()
    lam_tf = tf.constant(lam, dtype=tf.float32)
    flux_tf = tf.constant(flux, dtype=tf.float32)
    sigma_tf = tf.constant(sigma if sigma is not None else np.ones_like(flux),
                           dtype=tf.float32)

    def joint_log_prob(T, eps):
        T_prior = tfd.Uniform(low=100.0, high=1e5)
        eps_prior = tfd.Uniform(low=0.01, high=10.0)
        model = eps * planck_tf(lam_tf, T)
        likelihood = tfd.Normal(loc=model, scale=sigma_tf)
        return (T_prior.log_prob(T)
                + eps_prior.log_prob(eps)
                + tf.reduce_sum(likelihood.log_prob(flux_tf)))

    # NUTS
    kernel = tfp.mcmc.NoUTurnSampler(
        target_log_prob_fn=joint_log_prob,
        step_size=0.05,
    )
    adaptive = tfp.mcmc.TransformedTransitionKernel(
        inner_kernel=kernel,
        bijector=[tfp.bijectors.Softplus(), tfp.bijectors.Softplus()],
    )
    run = tfp.mcmc.sample_chain(
        num_results=1000,
        num_burnin_steps=500,
        current_state=[tf.constant(5778.0), tf.constant(1.0)],
        kernel=adaptive,
    )
    return run


def posterior_summary(samples_T):
    """Сводка по апостериорному распределению T."""
    _require_tfp()
    samples_T = np.asarray(samples_T)
    return {
        "mean": float(np.mean(samples_T)),
        "std": float(np.std(samples_T)),
        "median": float(np.median(samples_T)),
        "ci68": (float(np.percentile(samples_T, 16)),
                 float(np.percentile(samples_T, 84))),
        "ci95": (float(np.percentile(samples_T, 2.5)),
                 float(np.percentile(samples_T, 97.5))),
    }
