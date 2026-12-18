"""One feed-forward actor trunk and one training-only value network."""
from math import log

import torch
from torch import nn
from torch.distributions import Normal

from policy.skrl.models import mlp


class SharedActorCritic(nn.Module):
    def __init__(self, observation_size, action_sizes, settings):
        super().__init__()
        activation = settings["activation"]
        trunk = settings["actor_hidden_dims"]
        self.trunk = mlp(observation_size, trunk[:-1], trunk[-1], activation, 1., activate_output=True)
        self.heads = nn.ModuleDict({
            name: mlp(trunk[-1], settings["head_hidden_dims"][name], size, activation, .01)
            for name, size in action_sizes.items()
        })
        self.log_std = nn.Parameter(torch.full((sum(action_sizes.values()),), log(settings["initial_std"])))
        self.critic = mlp(observation_size, settings["critic_hidden_dims"], len(action_sizes), activation, 1.)

    def means(self, observations):
        features = self.trunk(observations)
        return torch.cat([head(features) for head in self.heads.values()], dim=-1)

    def distribution(self, observations):
        return Normal(self.means(observations), self.log_std.clamp(-5, 2).exp(), validate_args=False)

    def forward(self, observations, actions):
        distribution = self.distribution(observations)
        return distribution.log_prob(actions), distribution.entropy(), self.critic(observations)
