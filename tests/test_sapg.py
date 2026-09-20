import torch

from rl_games.algos_torch import models, network_builder
from rl_games.common.sapg import filter_leader


def test_coefficient_conditioned_policy_builds_and_runs():
    builder = network_builder.A2CBuilder()
    builder.load({
        'separate': True,
        'mlp': {
            'units': [16, 8],
            'activation': 'elu',
            'd2rl': False,
            'initializer': {'name': 'default'},
            'regularizer': {'name': 'None'},
        },
        'space': {'continuous': {
            'mu_activation': 'None',
            'sigma_activation': 'None',
            'mu_init': {'name': 'default'},
            'sigma_init': {'name': 'const_initializer', 'val': 0},
            'fixed_sigma': 'coef_cond',
        }},
    })
    model = models.ModelA2CContinuousLogStd(builder).build({
        'actions_num': 3,
        'input_shape': (5,),
        'num_seqs': 4,
        'value_size': 1,
        'normalize_value': True,
        'normalize_input': True,
        'type': 'extra_param',
        'coef_ids': torch.tensor([50.0, 0.0]),
        'coef_id_idx': 4,
    })
    obs = torch.tensor([
        [1.0, 2.0, 3.0, 4.0, 50.0],
        [1.0, 2.0, 3.0, 4.0, 0.0],
    ])

    output = model({'is_train': False, 'obs': obs, 'prev_actions': None, 'rnn_states': None})

    assert output['actions'].shape == (2, 3)
    assert model.running_mean_std.running_mean.shape == (4,)
    assert model.a2c_network.extra_params.shape == (2, 32)
    assert model.a2c_network.sigma.shape == (2, 3)


def test_filter_leader_keeps_full_leader_and_selected_follower_block():
    rollout = torch.arange(16)
    result = filter_leader(torch.cat((rollout, rollout)), 16, [0, 2], num_blocks=4)

    assert result.tolist() == [*range(16), *range(4, 8)]
