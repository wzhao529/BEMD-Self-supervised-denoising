"""Compute training targets on the network's output intensity scale."""

import torch


def deploy(prediction, measurement, amplification):
    return measurement + amplification * (prediction.float() - measurement)


@torch.no_grad()
def native_pair(noise, latent, amplification):
    # Generate the input with fresh noise and set the target so correction recovers the latent image.
    source = (latent + noise).clamp(-0.05, 1.05)
    return source, source + (latent - source) / amplification


def risk_difference(update, perturbed_update, baseline_residual, noise, epsilon):
    """Compute the per-voxel risk difference relative to a fixed predictor.

    With zero-mean Gaussian noise and matching covariance, a small one-sided
    perturbation estimates the divergence term in expectation. For the
    signal-dependent noise from empirical mode decomposition, it is an approximation.
    """
    u = update.float()
    return u.square() + 2 * baseline_residual.float() * u + 2 * noise * (perturbed_update.float() - u) / epsilon
