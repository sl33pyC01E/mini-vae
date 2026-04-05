#!/usr/bin/env python3
"""Latent refiner — trains alongside VAE on detached latents.

Direct residual prediction: RGB-only latent in, full 9ch latent out.
No noise schedule, no timesteps. Just learns the delta between
RGB-only and full encoder output. Route B warmup.

Architecture: lightweight 2D UNet (no timestep conditioning).
Operates per-frame on (C_lat, H_lat, W_lat) latent slices.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        h = self.act(self.norm1(x))
        h = self.conv1(h)
        h = self.act(self.norm2(h))
        h = self.conv2(h)
        return x + h


class LatentRefiner(nn.Module):
    """Small UNet for direct latent residual prediction.

    Takes RGB-only latent, predicts delta to reach full 9ch latent.
    Output = input + predicted_residual.

    Args:
        latent_channels: number of latent channels (e.g. 32)
        hidden_dim: internal channel width (default 128)
        n_blocks: residual blocks per level (default 2)
    """

    def __init__(self, latent_channels=32, hidden_dim=128, n_blocks=2):
        super().__init__()

        # Encoder
        self.conv_in = nn.Conv2d(latent_channels, hidden_dim, 3, padding=1)
        self.down_blocks = nn.ModuleList([
            ResBlock(hidden_dim) for _ in range(n_blocks)])
        self.down_conv = nn.Conv2d(hidden_dim, hidden_dim, 3, stride=2, padding=1)

        # Middle
        self.mid_blocks = nn.ModuleList([
            ResBlock(hidden_dim) for _ in range(n_blocks)])

        # Decoder
        self.up_conv = nn.ConvTranspose2d(hidden_dim, hidden_dim, 4, stride=2, padding=1)
        self.up_proj = nn.Conv2d(hidden_dim * 2, hidden_dim, 1)
        self.up_blocks = nn.ModuleList([
            ResBlock(hidden_dim) for _ in range(n_blocks)])

        self.conv_out = nn.Sequential(
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, latent_channels, 3, padding=1),
        )

    def forward(self, x):
        """Predict residual from RGB-only latent.

        Args:
            x: (B, C_lat, H, W) RGB-only latent

        Returns:
            (B, C_lat, H, W) predicted full latent (input + residual)
        """
        # Down
        h = self.conv_in(x)
        skip = h
        for block in self.down_blocks:
            h = block(h)
        h = self.down_conv(h)

        # Mid
        for block in self.mid_blocks:
            h = block(h)

        # Up
        h = self.up_conv(h)
        if h.shape[2:] != skip.shape[2:]:
            h = F.interpolate(h, size=skip.shape[2:], mode="nearest")
        h = torch.cat([h, skip], dim=1)
        h = self.up_proj(h)
        for block in self.up_blocks:
            h = block(h)

        residual = self.conv_out(h)
        return x + residual

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


class LatentRefinerObserver:
    """Manages latent refiner training alongside VAE.

    Each step:
      1. VAE encodes full 9ch input -> full_latent (detached)
      2. VAE encodes RGB-only input (aux zeroed) -> rgb_latent (detached)
      3. Refiner predicts full_latent from rgb_latent
      4. Loss = MSE(prediction, full_latent)
    """

    def __init__(self, latent_channels=32, hidden_dim=128, lr=1e-4,
                 device="cuda"):
        self.model = LatentRefiner(
            latent_channels=latent_channels,
            hidden_dim=hidden_dim,
        ).to(device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=0.01)
        self.device = device
        self.n_steps = 0

        pc = self.model.param_count()
        print(f"Latent refiner: {pc:,} params, hidden={hidden_dim}")

    def step(self, full_latent, rgb_latent):
        """One training step: predict full latent from RGB-only latent.

        Args:
            full_latent: (N, T, C, H, W) detached latent from full 9ch input.
            rgb_latent: (N, T, C, H, W) detached latent from RGB-only input.

        Returns:
            float loss value.
        """
        self.model.train()
        N, T, C, H, W = full_latent.shape
        x_target = full_latent.reshape(N * T, C, H, W).detach().float()
        x_rgb = rgb_latent.reshape(N * T, C, H, W).detach().float()

        pred = self.model(x_rgb)
        loss = F.mse_loss(pred, x_target)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.n_steps += 1

        return loss.item()

    def state_dict(self):
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "n_steps": self.n_steps,
        }

    def load_state_dict(self, sd):
        self.model.load_state_dict(sd["model"], strict=False)
        self.optimizer.load_state_dict(sd["optimizer"])
        self.n_steps = sd.get("n_steps", 0)
