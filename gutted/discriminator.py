#!/usr/bin/env python3
"""Temporal PatchGAN discriminator for Tiny Game VAE.

Operates on RGB channels only (3ch from the 7ch decoder output).
Concatenates T_window consecutive frames channel-wise for temporal awareness.
Uses spectral normalization and hinge loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _spectral_norm(module, use=True):
    """Conditionally apply spectral normalization."""
    if use:
        return nn.utils.spectral_norm(module)
    return module


class TemporalPatchGAN(nn.Module):
    """Multi-scale temporal patch discriminator.

    Input: concatenated RGB frames (T_window * 3 channels).
    Output: patch-level real/fake logits.
    """

    def __init__(self, in_channels=3, t_window=3, ndf=64, n_layers=4,
                 use_spectral_norm=True):
        super().__init__()
        self.t_window = t_window

        ch_in = in_channels * t_window
        layers = [
            nn.Conv2d(ch_in, ndf, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        ch = ndf
        for i in range(1, n_layers):
            ch_next = min(ch * 2, ndf * 8)
            layers.extend([
                _spectral_norm(
                    nn.Conv2d(ch, ch_next, 4, stride=2, padding=1),
                    use_spectral_norm),
                nn.LeakyReLU(0.2, inplace=True),
            ])
            ch = ch_next

        # Final 1-channel patch output
        layers.append(
            _spectral_norm(
                nn.Conv2d(ch, 1, 4, stride=1, padding=1),
                use_spectral_norm))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        """Forward pass.

        Args:
            x: (B, t_window*3, H, W) concatenated RGB frames.

        Returns:
            (B, 1, H', W') patch logits.
        """
        return self.model(x)


def build_temporal_patches(rgb_sequence, window=3):
    """Build temporal patch inputs from an RGB sequence.

    Args:
        rgb_sequence: (B, T, 3, H, W) RGB frames.
        window: number of consecutive frames to concatenate.

    Returns:
        (B*(T-window+1), window*3, H, W) concatenated patches.
    """
    B, T, C, H, W = rgb_sequence.shape
    assert T >= window, f"Need T >= {window}, got T={T}"
    patches = []
    for t in range(T - window + 1):
        # (B, window, 3, H, W) -> (B, window*3, H, W)
        patch = rgb_sequence[:, t:t + window].reshape(B, window * C, H, W)
        patches.append(patch)
    return torch.cat(patches, dim=0)  # (B*(T-window+1), window*3, H, W)


def hinge_loss_d(real_logits, fake_logits):
    """Discriminator hinge loss."""
    return (F.relu(1.0 - real_logits).mean()
            + F.relu(1.0 + fake_logits).mean())


def hinge_loss_g(fake_logits):
    """Generator hinge loss."""
    return -fake_logits.mean()


def logistic_loss_d(real_logits, fake_logits):
    """Non-saturating logistic discriminator loss. Never zero gradient."""
    return (F.softplus(-real_logits).mean()
            + F.softplus(fake_logits).mean())


def logistic_loss_g(fake_logits):
    """Non-saturating logistic generator loss. Never zero gradient."""
    return F.softplus(-fake_logits).mean()
