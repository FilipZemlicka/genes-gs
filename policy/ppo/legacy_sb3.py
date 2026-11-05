"""Inference for the original six independent SB3 PPO zip files.

Only JSON metadata and weights_only Torch tensors are read. No SB3 installation,
cloudpickle deserialization, optimizer migration or actor reinitialization.
"""
import io
import json
from pathlib import Path
import re
import zipfile

import torch
from torch import nn

NAMES = ("waist", "right_arm", "left_arm", "right_fingers", "left_fingers", "direction")


def read_manifest(directory):
    manifest = json.loads((Path(directory)/"separate_policy_manifest.json").read_text())
    if manifest.get("format_version") != 1 or tuple(manifest["policy_names"]) != NAMES:
        raise ValueError("Expected a version-1 six-policy separate PPO manifest")
    return manifest


def discover_legacy_checkpoints(directory, pattern="model_*.zip"):
    """Require complete six-file sets; fail rather than silently skip missing files."""
    directory = Path(directory)
    manifest = read_manifest(directory)
    sets = [{p.name for p in (directory/name).glob(pattern)} for name in NAMES]
    if not sets[0] or any(paths != sets[0] for paths in sets):
        raise ValueError("Checkpoint sets must be nonempty and identical for all six policies")
    result = []
    for filename in sets[0]:
        match = re.fullmatch(r"model_(\d+)\.zip", filename)
        if match:
            result.append((int(match[1]), Path(filename)))
        elif filename == "model_final.zip":
            result.append((int(manifest["global_timesteps"]), Path(filename)))
        else:
            raise ValueError(f"Unsupported legacy checkpoint filename: {filename}")
    return sorted(result, key=lambda item: (item[0],item[1].name))


class SB3ActorCritic(nn.Module):
    def __init__(self, spec):
        super().__init__()
        width, actions = int(spec["observation_dim"]), len(spec["action_names"])
        arch = spec["network_architecture"]
        def branch(sizes):
            layers, previous = [], width
            for size in sizes:
                layers.extend((nn.Linear(previous,size), nn.Tanh()))
                previous = size
            return nn.Sequential(*layers)
        self.mlp_extractor = nn.Module()
        self.mlp_extractor.policy_net = branch(arch["pi"])
        self.mlp_extractor.value_net = branch(arch["vf"])
        self.action_net = nn.Linear(arch["pi"][-1],actions)
        self.value_net = nn.Linear(arch["vf"][-1],1)
        self.log_std = nn.Parameter(torch.zeros(actions))

    def forward(self, observation):
        return self.action_net(self.mlp_extractor.policy_net(observation))

    def load_zip(self, path):
        with zipfile.ZipFile(path) as archive:
            data = json.loads(archive.read("data"))
            kwargs = data["policy_kwargs"]
            if "activation_fn" in kwargs:
                raise ValueError("This importer supports the original default Tanh MlpPolicy only")
            if kwargs.get("net_arch") != {
                "pi": [layer.out_features for layer in self.mlp_extractor.policy_net if isinstance(layer,nn.Linear)],
                "vf": [layer.out_features for layer in self.mlp_extractor.value_net if isinstance(layer,nn.Linear)],
            }:
                raise ValueError(f"Network architecture differs from the manifest: {path}")
            weights = torch.load(io.BytesIO(archive.read("policy.pth")),map_location="cpu",weights_only=True)
        self.load_state_dict(weights,strict=True)
        if not all(torch.isfinite(value).all() for value in self.state_dict().values()):
            raise ValueError(f"Nonfinite checkpoint weights: {path}")
        self.eval().requires_grad_(False)
        return int(data["num_timesteps"])


class LegacySeparatePPO:
    def __init__(self, env, directory, reward_config):
        from task.chairman import rewards
        from utils.rewards import RewardManager
        self.env, self.directory = env, Path(directory)
        self.manifest = read_manifest(directory)
        self.models = {("walking" if name == "direction" else name):
                       SB3ActorCritic(self.manifest["policies"][name]).to(env.device) for name in NAMES}
        self.reward_manager = RewardManager(reward_config,env.scenario.num_stages,env.device,task_module=rewards)
        env.include_contacts = True
        env.include_reward_joint_targets = self.reward_manager.requires_joint_targets
        self.env_steps = 0

    def load(self, checkpoint, *, training=False):
        if training:
            raise ValueError("Legacy import supports evaluation only; training uses native MultiPPO checkpoints")
        filename = Path(checkpoint).name
        if Path(checkpoint).parent != Path(".") or not re.fullmatch(r"model_(?:\d+|final)\.zip", filename):
            raise ValueError("Select model_final.zip or model_<step>.zip")
        steps = []
        for name in NAMES:
            model = self.models["walking" if name == "direction" else name]
            steps.append(model.load_zip(self.directory/name/filename))
        if len(set(steps)) != 1:
            raise ValueError(f"The six checkpoints have different training steps: {steps}")
        self.env_steps = steps[0]

    @torch.no_grad()
    def act(self, observation, deterministic=True):
        actions = observation.new_zeros((self.env.num_envs,self.env.num_actions))
        selected = self.env.policy_observations(observation)
        for name in NAMES:
            model = self.models["walking" if name == "direction" else name]
            local = model(selected[name])
            if not deterministic:
                local += torch.randn_like(local)*model.log_std.exp()
            ids = self.env.legacy_action_indices[name]
            actions[:,ids] = local.clamp(self.env.action_space.low[ids],self.env.action_space.high[ids])
        return actions, {}
