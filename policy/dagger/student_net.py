"""Frozen RGB encoder and recurrent six-head Chairman student."""
import torch
from torch import nn

from configs.g1 import G1_JOINT_NAMES
from policy.layout import ACTION_GROUPS


EMBEDDING_SIZE = 512
PROPRIO_SIZE = 2 * len(G1_JOINT_NAMES) + 6


class FrozenResNet18(nn.Module):
    def __init__(self, *, pretrained, weights_path=None):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained and weights_path is None else None
        self.net = resnet18(weights=weights, progress=False)
        if pretrained and weights_path is not None:
            self.net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        self.net.fc = nn.Identity()
        self.net.to(memory_format=torch.channels_last)
        self.register_buffer("mean", torch.tensor((.485, .456, .406))[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor((.229, .224, .225))[None, :, None, None], persistent=False)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # Keep BatchNorm statistics fixed, including after recursive train() calls.
        return super().train(False)

    @torch.no_grad()
    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.dtype != torch.uint8:
            raise ValueError("ResNet-18 expects uint8 RGB [N, H, W, 3]")
        image = rgb.permute(0, 3, 1, 2).to(dtype=self.mean.dtype)
        image.mul_(1 / 255).sub_(self.mean).div_(self.std)
        return self.net(image)


class ProprioNormalizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(PROPRIO_SIZE))
        self.register_buffer("m2", torch.zeros(PROPRIO_SIZE))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))

    @torch.no_grad()
    def observe(self, samples):
        flat = samples.reshape(-1, PROPRIO_SIZE)
        variance, mean = torch.var_mean(flat, dim=0, correction=0)
        count = self.count + len(flat)
        delta = mean - self.mean
        self.mean.add_(delta * (len(flat) / count))
        self.m2.add_(variance * len(flat) + delta.square() * (self.count * len(flat) / count))
        self.count.copy_(count)

    def forward(self, values):
        variance = torch.where(self.count > 1, self.m2 / self.count.clamp_min(1), 1.0)
        return ((values - self.mean) * variance.clamp_min(.05**2).rsqrt()).clamp(-10, 10)


def _hidden_layers(input_size, widths):
    layers = []
    for width in widths:
        layers.extend((nn.Linear(input_size, width), nn.SiLU()))
        input_size = width
    return layers


class StudentNet(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.hidden_size = settings["gru_size"]
        self.normalizer = ProprioNormalizer()
        self.gru = nn.GRUCell(EMBEDDING_SIZE + PROPRIO_SIZE, self.hidden_size)
        shared = settings["shared_hidden_dims"]
        head = settings["head_hidden_dims"]
        self.shared = nn.Sequential(*_hidden_layers(self.hidden_size, shared))
        self.heads = nn.ModuleDict({
            name: nn.Sequential(*_hidden_layers(shared[-1], head), nn.Linear(head[-1], len(actions)), nn.Tanh())
            for name, actions in ACTION_GROUPS.items()
        })

    def recurrent_inputs(self, embeddings, proprio):
        return torch.cat((embeddings.to(proprio.dtype), self.normalizer(proprio)), dim=-1)

    def recurrent_step(self, features, hidden, reset):
        return self.gru(features, hidden.masked_fill(reset[:, None], 0))

    def unroll(self, embeddings, proprio, resets, hidden):
        """Unroll [T, B, ...] with independent per-world episode boundaries."""
        outputs = []
        inputs = self.recurrent_inputs(embeddings, proprio)
        for features, reset in zip(inputs, resets):
            hidden = self.recurrent_step(features, hidden, reset)
            outputs.append(hidden)
        return torch.stack(outputs)

    def actions(self, hidden):
        shared = self.shared(hidden)
        return {name: head(shared) for name, head in self.heads.items()}
