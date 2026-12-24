"""Unit tests for EPO (arXiv:2503.19037) and asymmetric-critic EPO/SAPG in rl_games."""

import tempfile
import gym
import numpy as np
import torch
from rl_games.common import env_configurations, vecenv
from rl_games.torch_runner import Runner


class _SyntheticAsymmetricVecEnv(vecenv.IVecEnv):
    """Lightweight vectorized env with block-dependent rewards to test EPO evolution."""

    def __init__(self, num_actors=16, obs_dim=8, state_dim=14, act_dim=4, block_size=4, asymmetric=True):
        self.num_actors = num_actors
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.block_size = block_size
        self.asymmetric = asymmetric
        self.step_count = torch.zeros(num_actors, dtype=torch.long)
        # Give block 0 highest true_objective, block 2 lowest, block 3 is master
        self.block_bonus = torch.tensor([10.0, 5.0, -8.0, 2.0], dtype=torch.float32)

    def get_env_info(self):
        info = {
            "observation_space": gym.spaces.Box(-1.0, 1.0, (self.obs_dim,), dtype=np.float32),
            "action_space": gym.spaces.Box(-1.0, 1.0, (self.act_dim,), dtype=np.float32),
            "agents": 1,
            "value_size": 1,
        }
        if self.asymmetric:
            info["state_space"] = gym.spaces.Box(-1.0, 1.0, (self.state_dim,), dtype=np.float32)
        return info

    def _make_obs(self):
        obs = torch.randn(self.num_actors, self.obs_dim, dtype=torch.float32) * 0.1
        if self.asymmetric:
            states = torch.randn(self.num_actors, self.state_dim, dtype=torch.float32) * 0.1
            return {"obs": obs, "states": states}
        return {"obs": obs}

    def reset(self):
        self.step_count.zero_()
        return self._make_obs()

    def step(self, actions):
        self.step_count += 1
        dones = (self.step_count >= 4).to(torch.uint8)
        block_ids = torch.arange(self.num_actors) // self.block_size
        rewards = self.block_bonus[block_ids % len(self.block_bonus)] - 0.05 * (actions ** 2).sum(dim=-1).cpu()
        self.step_count = torch.where(dones.bool(), torch.zeros_like(self.step_count), self.step_count)
        infos = {
            "true_objective": self.block_bonus[block_ids % len(self.block_bonus)].clone(),
        }
        return self._make_obs(), rewards, dones, infos

    def get_number_of_agents(self):
        return 1


def _make_config(env_name, train_dir, num_actors=16, block_size=4, asymmetric=True, expl_reward_type="entropy"):
    cfg = {
        "params": {
            "seed": 42,
            "algo": {"name": "a2c_continuous"},
            "model": {"name": "continuous_a2c_logstd"},
            "network": {
                "name": "actor_critic",
                "separate": False,
                "space": {
                    "continuous": {
                        "mu_activation": "None",
                        "sigma_activation": "None",
                        "mu_init": {"name": "default"},
                        "sigma_init": {"name": "const_initializer", "val": 0},
                        "fixed_sigma": "coef_cond",
                    }
                },
                "mlp": {
                    "units": [32, 32],
                    "activation": "elu",
                    "d2rl": False,
                    "initializer": {"name": "default"},
                    "regularizer": {"name": "None"},
                },
            },
            "config": {
                "name": "test_epo",
                "env_name": env_name,
                "device": "cpu",
                "device_name": "cpu",
                "multi_gpu": False,
                "ppo": True,
                "mixed_precision": False,
                "normalize_input": True,
                "normalize_value": True,
                "value_bootstrap": True,
                "num_actors": num_actors,
                "reward_shaper": {"scale_value": 1.0},
                "normalize_advantage": True,
                "gamma": 0.99,
                "tau": 0.95,
                "learning_rate": 3e-4,
                "lr_schedule": "adaptive",
                "kl_threshold": 0.016,
                "score_to_win": 1e9,
                "max_epochs": 4,
                "save_best_after": 100,
                "save_frequency": 0,
                "print_stats": False,
                "grad_norm": 1.0,
                "entropy_coef": 0.0,
                "truncate_grads": True,
                "e_clip": 0.2,
                "horizon_length": 8,
                "minibatch_size": 32,
                "mini_epochs": 2,
                "critic_coef": 2.0,
                "clip_value": True,
                "seq_length": 4,
                "bounds_loss_coef": 0.0001,
                "train_dir": train_dir,
                "epo": True,
                "expl_type": "mixed_expl_learn_param",
                "expl_reward_type": expl_reward_type,
                "expl_reward_coef_scale": 0.05,
                "expl_coef_block_size": block_size,
                "use_others_experience": "lf",
                "off_policy_ratio": 1.0,
                "epo_config": {
                    "warmup_frames": 0,
                    "warmup_epochs": 2,
                    "interval_frames": 0,
                    "interval_epochs": 1,
                    "replace_fraction": 0.34,
                    "elite_fraction": 0.67,
                    "mutation_std": 0.05,
                    "evolve_sigma": True,
                    "evolve_central_critic": True,
                    "min_episodes_per_block": 1,
                },
            },
        }
    }
    if asymmetric:
        cfg["params"]["config"]["central_value_config"] = {
            "minibatch_size": 32,
            "mini_epochs": 2,
            "learning_rate": 5e-4,
            "kl_threshold": 0.016,
            "clip_value": True,
            "normalize_input": True,
            "truncate_grads": True,
            "network": {
                "name": "actor_critic",
                "central_value": True,
                "mlp": {
                    "units": [32, 32],
                    "activation": "elu",
                    "d2rl": False,
                    "initializer": {"name": "default"},
                    "regularizer": {"name": "None"},
                },
            },
        }
    return cfg


def test_epo_asymmetric_critic_and_evolution():
    env_name = "_unit_test_epo_asym_env"
    vecenv.register(
        "TEST_EPO_ASYM",
        lambda config_name, num_actors, **kwargs: _SyntheticAsymmetricVecEnv(
            num_actors=num_actors, asymmetric=True
        ),
    )
    env_configurations.register(env_name, {"vecenv_type": "TEST_EPO_ASYM", "env_creator": lambda **kw: None})

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _make_config(env_name, tmpdir, num_actors=16, block_size=4, asymmetric=True)
        runner = Runner()
        runner.load(cfg)
        agent = runner.algo_factory.create(runner.algo_name, base_name="run", params=runner.params)

        # Keep object identity of extra_params before training to verify in-place mutation
        actor_param_obj = agent.model.a2c_network.extra_params
        cv_param_obj = agent.central_value_net.model.a2c_network.extra_params
        master_before = actor_param_obj.data[3].clone()

        agent.train()

        # Verify evolution actually happened and parameter objects were mutated in-place (not detached from Adam)
        assert agent.epo_manager.num_evolutions >= 2, f"Expected >=2 evolutions, got {agent.epo_manager.num_evolutions}"
        assert agent.model.a2c_network.extra_params is actor_param_obj
        assert agent.central_value_net.model.a2c_network.extra_params is cv_param_obj
        assert actor_param_obj in agent.optimizer.state
        assert cv_param_obj in agent.central_value_net.optimizer.state
        # Master row was updated by Adam, never overwritten as a replaced worst follower
        assert not torch.isnan(actor_param_obj.data).any()
        assert not torch.isnan(cv_param_obj.data).any()
        assert not torch.allclose(actor_param_obj.data[3], master_before)

        # Verify checkpoint save & restore with EPO + central critic state
        ckpt_path = f"{tmpdir}/epo_ckpt"
        agent.save(ckpt_path)
        agent.restore(ckpt_path + ".pth")
        assert agent.epo_manager.num_evolutions >= 2


def test_epo_symmetric_no_intrinsic_reward():
    env_name = "_unit_test_epo_sym_env"
    vecenv.register(
        "TEST_EPO_SYM",
        lambda config_name, num_actors, **kwargs: _SyntheticAsymmetricVecEnv(
            num_actors=num_actors, asymmetric=False
        ),
    )
    env_configurations.register(env_name, {"vecenv_type": "TEST_EPO_SYM", "env_creator": lambda **kw: None})

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = _make_config(
            env_name, tmpdir, num_actors=16, block_size=4, asymmetric=False, expl_reward_type="none"
        )
        runner = Runner()
        runner.load(cfg)
        agent = runner.algo_factory.create(runner.algo_name, base_name="run", params=runner.params)
        agent.train()
        assert agent.epo_manager.num_evolutions >= 2
        assert torch.all(agent.intr_reward_coef == 0.0)


if __name__ == "__main__":
    test_epo_asymmetric_critic_and_evolution()
    test_epo_symmetric_no_intrinsic_reward()
    print("ALL EPO TESTS PASSED")
