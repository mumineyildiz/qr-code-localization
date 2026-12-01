"""Compact illumination-guided Retinex/U-Net model inspired by Ma et al. (2025)."""

from functools import lru_cache
from pathlib import Path

import cv2 as cv
import torch
from torch import nn
from torch.nn import functional as F


WEIGHTS = Path(__file__).resolve().parent / "models" / "qr_retinex_unet_lolv1.pt"


class IlluminationAttention(nn.Module):
    """Use an illumination feature to modulate channel-wise attention values."""

    def __init__(self, channels, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(1, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.light = nn.Conv2d(channels, channels, 1)
        self.scale = nn.Parameter(torch.ones(1, heads, 1, 1))
        self.project = nn.Conv2d(channels, channels, 1)
        self.position = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)

    def forward(self, image, illumination):
        batch, channels, height, width = image.shape
        query, key, value = self.qkv(self.norm(image)).chunk(3, dim=1)
        query = F.normalize(query.reshape(batch, self.heads, channels // self.heads, -1), dim=-1)
        key = F.normalize(key.reshape_as(query), dim=-1)
        value = (value * (2 * self.light(illumination).sigmoid())).reshape_as(query)
        weights = (self.scale * (key @ query.transpose(-1, -2))).softmax(dim=-1)
        features = (weights @ value).reshape(batch, channels, height, width)
        return image + self.project(features) + self.position(image)


class RetinexUNet(nn.Module):
    """Estimate an RGB gain and use its context to predict a residual denoising correction."""

    def __init__(self):
        super().__init__()
        channels = 8
        self.illumination = nn.Sequential(
            nn.Conv2d(4, channels, 1),
            nn.Conv2d(channels, channels, 5, padding=2, groups=channels), nn.GELU(),
            nn.Conv2d(channels, channels, 5, padding=2, groups=channels), nn.GELU(),
        )
        self.gain_map = nn.Conv2d(channels, 3, 1)
        self.context = nn.Conv2d(channels + 3, channels, 1)
        self.input = nn.Conv2d(3, channels, 3, padding=1)
        self.encode = IlluminationAttention(channels, 1)
        self.down = nn.Conv2d(channels, channels * 2, 2, stride=2)
        self.down_light = nn.Conv2d(channels, channels * 2, 2, stride=2)
        self.bottleneck = IlluminationAttention(channels * 2, 2)
        self.merge = nn.Conv2d(channels * 3, channels, 1)
        self.decode = IlluminationAttention(channels, 1)
        self.output = nn.Conv2d(channels, 3, 3, padding=1)
        nn.init.zeros_(self.gain_map.weight)
        nn.init.zeros_(self.gain_map.bias)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def brighten(self, image):
        context = self.illumination(torch.cat((image, image.mean(dim=1, keepdim=True)), dim=1))
        gain = 8 * self.gain_map(context).sigmoid()
        return image * gain, self.context(torch.cat((context, gain), dim=1))

    def forward(self, image):
        bright, illumination = self.brighten(image)
        skip = self.encode(self.input(bright), illumination)
        encoded = self.bottleneck(self.down(skip), self.down_light(illumination))
        up = F.interpolate(encoded, size=skip.shape[-2:], mode="nearest")
        fused = self.merge(torch.cat((skip, up), dim=1))
        return bright, bright + self.output(self.decode(fused, illumination))


@lru_cache(maxsize=2)
def load_model(path=WEIGHTS):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = RetinexUNet().to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


@torch.inference_mode()
def enhance_gray(model, frame, *, use_denoiser=False):
    """Convert the learned illumination output into an 8-bit grayscale image."""
    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255)
    if use_denoiser:
        _, improved = model(image)
    else:
        improved, _ = model.brighten(image)
    output = improved[0].permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().numpy()
    return cv.cvtColor(output, cv.COLOR_RGB2GRAY)
