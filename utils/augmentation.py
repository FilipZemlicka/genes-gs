"""Batched sensor and actuator noise for Chairman rollouts."""

from math import isfinite

import torch


def nonnegative(value, name):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


class GaussianNoise:
    """Cache per-feature standard deviations on the rollout device."""

    def __init__(self, fields, reference, settings=None):
        settings = {} if settings is None else settings
        if not isinstance(settings, dict) or set(settings) - {"scale", "std"}:
            raise ValueError("Gaussian noise accepts scale and std")
        scale = nonnegative(settings.get("scale", 0), "noise scale")
        std = settings.get("std", {})
        if not isinstance(std, dict):
            raise ValueError("noise std must map field names to standard deviations")
        self.std = None
        values = {name: nonnegative(value, f"noise std for {name}") * scale for name, value in std.items()}
        if not any(values.values()):
            return
        unknown = set(values) - fields.keys()
        if unknown:
            raise ValueError(f"Unknown noise fields: {', '.join(sorted(map(str, unknown)))}")
        widths = [0.0] * max(span.stop for span in fields.values())
        for name, value in values.items():
            span = fields[name]
            widths[span] = [value] * (span.stop - span.start)
        self.std = reference.new_tensor(widths)

    def __call__(self, values):
        if self.std is None:
            return values
        return torch.addcmul(values, torch.randn_like(values), self.std)


def rgb_brightness_noise(rgb, std):
    """Apply one brightness offset per uint8 image, shared by pixels and channels."""
    if std == 0:
        return rgb
    offset = torch.randn((len(rgb), 1, 1, 1), device=rgb.device).mul_(std * 255).round_()
    return (rgb + offset).clamp_(0, 255).to(rgb.dtype)
