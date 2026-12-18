"""Neural networks using skrl's Gaussian and deterministic model interfaces."""
from math import isfinite, log

import torch
from torch import nn
from skrl.models.torch import Model, GaussianMixin, DeterministicMixin


def mlp(inputs, hidden, outputs, activation, output_gain, *, activate_output=False):
    activations = {'elu': nn.ELU, 'relu': nn.ReLU, 'tanh': nn.Tanh, 'silu': nn.SiLU}
    if activation not in activations or not hidden or any(type(width) is not int or width < 1 for width in hidden):
        raise ValueError('Models require a supported activation and positive hidden dimensions')
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), activations[activation]()))
        inputs = width
    output = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(output.weight, gain=output_gain)
    nn.init.zeros_(output.bias)
    layers.append(output)
    if activate_output:
        layers.append(activations[activation]())
    return nn.Sequential(*layers)


class _ChairmanModel(Model):
    @torch.no_grad()
    def broadcast_parameters(self, *, rank=0):
        """Synchronize each network with one tensor collective on its own device."""
        parameters = tuple(self.parameters())
        sizes = [parameter.numel() for parameter in parameters]
        weights = torch.cat([parameter.flatten() for parameter in parameters])
        torch.distributed.broadcast(weights, src=rank)
        for parameter, values in zip(parameters, weights.split(sizes)):
            parameter.copy_(values.view_as(parameter))


class GaussianActor(GaussianMixin, _ChairmanModel):
    def __init__(self, observation_space, state_space, action_space, device, settings):
        Model.__init__(self, observation_space=observation_space, state_space=state_space,
                       action_space=action_space, device=device)
        GaussianMixin.__init__(self, clip_actions=False, min_log_std=-5., max_log_std=2.)
        std = settings['initial_std']
        if not isfinite(std) or std <= 0:
            raise ValueError('initial_std must be finite and positive')
        self.net = mlp(self.num_observations, settings['actor_hidden_dims'], self.num_actions,
                       settings['activation'], .01)
        self.log_std = nn.Parameter(torch.full((self.num_actions,), log(std)))

    def compute(self, inputs, role=''):
        return self.net(inputs['observations']), {'log_std': self.log_std}


class ValueCritic(DeterministicMixin, _ChairmanModel):
    def __init__(self, observation_space, state_space, action_space, device, settings):
        Model.__init__(self, observation_space=observation_space, state_space=state_space,
                       action_space=action_space, device=device)
        DeterministicMixin.__init__(self)
        self.net = mlp(self.num_states, settings['critic_hidden_dims'], 1, settings['activation'], 1.)

    def compute(self, inputs, role=''):
        return self.net(inputs['states']), {}
