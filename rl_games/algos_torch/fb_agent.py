import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.tensorboard import SummaryWriter

from rl_games.algos_torch import torch_ext
from rl_games.algos_torch.running_mean_std import RunningMeanStd
from rl_games.algos_torch.sac_helper import SquashedNormal
from rl_games.common import experience, vecenv
from rl_games.common.a2c_common import print_statistics
from rl_games.common.player import BasePlayer
from rl_games.common.tr_helpers import unsqueeze_obs
from rl_games.interfaces.base_algorithm import BaseAlgorithm


def _mlp(input_dim, units, output_dim, activation_name):
    activations = {
        "relu": nn.ReLU,
        "elu": nn.ELU,
        "tanh": nn.Tanh,
        "gelu": nn.GELU,
        "swish": nn.SiLU,
    }
    activation = activations.get(activation_name, nn.ELU)
    layers = []
    last_dim = input_dim
    for unit in units:
        layers += [nn.Linear(last_dim, unit), activation()]
        last_dim = unit
    layers.append(nn.Linear(last_dim, output_dim))
    return nn.Sequential(*layers)


class FBModel(nn.Module):
    def __init__(self, obs_dim, action_dim, z_dim, units, activation, normalize_input, log_std_bounds):
        super().__init__()
        self.z_dim = z_dim
        self.action_dim = action_dim
        self.normalize_input = normalize_input
        self.log_std_bounds = log_std_bounds
        if normalize_input:
            self.running_mean_std = RunningMeanStd((obs_dim,))

        actor_out_dim = action_dim * 2
        self.actor = _mlp(obs_dim + z_dim, units, actor_out_dim, activation)
        self.forward_net1 = _mlp(obs_dim + action_dim + z_dim, units, z_dim, activation)
        self.forward_net2 = _mlp(obs_dim + action_dim + z_dim, units, z_dim, activation)
        self.forward_target_net1 = _mlp(obs_dim + action_dim + z_dim, units, z_dim, activation)
        self.forward_target_net2 = _mlp(obs_dim + action_dim + z_dim, units, z_dim, activation)
        self.backward_net = _mlp(obs_dim, units, z_dim, activation)
        self.aux_critic1 = _mlp(obs_dim + action_dim + z_dim, units, 1, activation)
        self.aux_critic2 = _mlp(obs_dim + action_dim + z_dim, units, 1, activation)
        self.aux_target_critic1 = _mlp(obs_dim + action_dim + z_dim, units, 1, activation)
        self.aux_target_critic2 = _mlp(obs_dim + action_dim + z_dim, units, 1, activation)
        self.update_targets(tau=1.0)

    def norm_obs(self, obs):
        if self.normalize_input:
            return self.running_mean_std(obs)
        return obs

    def sample_z(self, batch_size, device):
        z = torch.randn(batch_size, self.z_dim, device=device)
        return self.project_z(z)

    def project_z(self, z):
        return torch.sqrt(torch.tensor(float(self.z_dim), device=z.device)) * nn.functional.normalize(z, dim=-1)

    def actor_dist(self, obs, z):
        mu, log_std = self.actor(torch.cat([obs, z], dim=-1)).chunk(2, dim=-1)
        low, high = self.log_std_bounds
        log_std = torch.tanh(log_std)
        log_std = low + 0.5 * (high - low) * (log_std + 1.0)
        return SquashedNormal(mu, log_std.exp())

    def forward_features(self, obs, action, z):
        x = torch.cat([obs, action, z], dim=-1)
        return self.forward_net1(x), self.forward_net2(x)

    def target_forward_features(self, obs, action, z):
        x = torch.cat([obs, action, z], dim=-1)
        return self.forward_target_net1(x), self.forward_target_net2(x)

    def backward_features(self, obs):
        return self.project_z(self.backward_net(obs))

    def aux_q(self, obs, action, z):
        x = torch.cat([obs, action, z], dim=-1)
        return self.aux_critic1(x), self.aux_critic2(x)

    def target_aux_q(self, obs, action, z):
        x = torch.cat([obs, action, z], dim=-1)
        return self.aux_target_critic1(x), self.aux_target_critic2(x)

    def update_targets(self, tau):
        with torch.no_grad():
            for source, target in (
                (self.forward_net1, self.forward_target_net1),
                (self.forward_net2, self.forward_target_net2),
                (self.aux_critic1, self.aux_target_critic1),
                (self.aux_critic2, self.aux_target_critic2),
            ):
                for src_param, tgt_param in zip(source.parameters(), target.parameters()):
                    tgt_param.data.lerp_(src_param.data, tau)

    def is_rnn(self):
        return False


class FBAgent(BaseAlgorithm):
    def __init__(self, base_name, params):
        self.config = params["config"]
        self.base_init(base_name, self.config)

        action_space = self.env_info["action_space"]
        self.actions_num = action_space.shape[0]
        self.action_low = torch.tensor(action_space.low, device=self._device, dtype=torch.float32)
        self.action_high = torch.tensor(action_space.high, device=self._device, dtype=torch.float32)
        self.action_scale = (self.action_high - self.action_low) / 2.0
        self.action_bias = (self.action_high + self.action_low) / 2.0

        network_cfg = params.get("network", {})
        mlp_cfg = network_cfg.get("mlp", {})
        units = mlp_cfg.get("units", [256, 256])
        activation = mlp_cfg.get("activation", "elu")
        self.z_dim = self.config.get("z_dim", self.env_info["observation_space"].shape[0])
        self.gamma = self.config.get("gamma", 0.99)
        self.critic_tau = self.config.get("critic_tau", 0.01)
        self.batch_size = self.config["batch_size"]
        self.num_steps_per_episode = self.config.get("num_steps_per_episode", 1)
        self.num_updates_per_step = self.config.get("num_updates_per_step", 1)
        self.num_warmup_steps = self.config.get("num_warmup_steps", 100)
        self.policy_frequency = self.config.get("policy_frequency", 2)
        self.update_counter = 0
        self.ortho_coef = self.config.get("ortho_coef", 1.0)
        self.aux_coef = self.config.get("aux_coef", 1.0)
        self.fb_actor_coef = self.config.get("fb_actor_coef", 1.0)
        self.actor_grad_clip = self.config.get("actor_grad_clip", 1.0)
        self.critic_grad_clip = self.config.get("critic_grad_clip", 1.0)
        self.value_bootstrap = self.config.get("value_bootstrap", True)
        self.enable_mixed_precision = self.config.get("mixed_precision", False)
        self.amp_dtype = torch.bfloat16 if self.enable_mixed_precision else torch.float32

        self.model = FBModel(
            obs_dim=self.env_info["observation_space"].shape[0],
            action_dim=self.actions_num,
            z_dim=self.z_dim,
            units=units,
            activation=activation,
            normalize_input=self.config.get("normalize_input", False),
            log_std_bounds=network_cfg.get("log_std_bounds", [-5, 2]),
        ).to(self._device)

        lr = float(self.config.get("learning_rate", 3e-4))
        self.actor_optimizer = optim.Adam(self.model.actor.parameters(), lr=float(self.config.get("actor_lr", lr)))
        self.forward_optimizer = optim.Adam(
            list(self.model.forward_net1.parameters())
            + list(self.model.forward_net2.parameters())
            + list(self.model.backward_net.parameters()),
            lr=float(self.config.get("critic_lr", lr)),
        )
        self.aux_optimizer = optim.Adam(
            list(self.model.aux_critic1.parameters()) + list(self.model.aux_critic2.parameters()),
            lr=float(self.config.get("aux_lr", lr)),
        )

        self.replay_buffer = experience.VectorizedReplayBuffer(
            self.env_info["observation_space"].shape,
            self.env_info["action_space"].shape,
            self.config["replay_buffer_size"],
            self._device,
        )

        self.algo_observer = self.config["features"]["observer"]
        self.global_rank = int(os.getenv("RANK", "0"))
        if self.global_rank == 0:
            self.writer = SummaryWriter(self.summaries_dir)
        else:
            class _DummyWriter:
                def add_scalar(self, *_, **__):
                    pass

                def close(self):
                    pass

            self.writer = _DummyWriter()

    def base_init(self, base_name, config):
        self.env_config = config.get("env_config", {})
        self.num_actors = config.get("num_actors", 1)
        self.env_name = config["env_name"]
        self.env_info = config.get("env_info")
        self.vec_env = None
        if self.env_info is None:
            self.vec_env = vecenv.create_vec_env(self.env_name, self.num_actors, **self.env_config)
            self.env_info = self.vec_env.get_env_info()
        else:
            self.vec_env = config.get("vec_env")

        self._device = config.get("device", "cuda:0")
        self.ppo_device = self._device
        self.rewards_shaper = config["reward_shaper"]
        self.observation_space = self.env_info["observation_space"]
        self.is_train = config.get("is_train", True)
        self.save_best_after = config.get("save_best_after", 500)
        self.print_stats = config.get("print_stats", True)
        self.name = base_name
        self.max_epochs = config.get("max_epochs", -1)
        self.max_frames = config.get("max_frames", -1)
        self.save_freq = config.get("save_frequency", 0)
        self.num_agents = self.env_info.get("agents", 1)
        self.obs_shape = self.observation_space.shape
        self.games_to_track = config.get("games_to_track", 100)
        self.game_rewards = torch_ext.AverageMeter(1, self.games_to_track).to(self._device)
        self.game_lengths = torch_ext.AverageMeter(1, self.games_to_track).to(self._device)
        self.obs = None
        self.frame = 0
        self.epoch_num = 0
        self.last_mean_rewards = -1000000000
        self.train_dir = config.get("train_dir", "runs")
        self.experiment_name = config.get("name", base_name) + datetime.now().strftime("_%d-%H-%M-%S")
        self.experiment_dir = os.path.join(self.train_dir, self.experiment_name)
        self.nn_dir = os.path.join(self.experiment_dir, "nn")
        self.summaries_dir = os.path.join(self.experiment_dir, "summaries")
        os.makedirs(self.nn_dir, exist_ok=True)
        os.makedirs(self.summaries_dir, exist_ok=True)
        self.is_tensor_obses = False
        self.rnn_states = None
        self.is_rnn = False

    @property
    def device(self):
        return self._device

    def init_tensors(self):
        batch_size = self.num_agents * self.num_actors
        self.current_rewards = torch.zeros(batch_size, dtype=torch.float32, device=self._device)
        self.current_lengths = torch.zeros(batch_size, dtype=torch.float32, device=self._device)
        self.dones = torch.zeros((batch_size,), dtype=torch.uint8, device=self._device)

    def set_eval(self):
        self.model.eval()

    def set_train(self):
        self.model.train()

    def get_weights(self):
        state = {"model": self.model.state_dict()}
        return state

    def save(self, fn):
        torch_ext.save_checkpoint(fn, self.get_full_state_weights())

    def set_weights(self, weights):
        self.model.load_state_dict(weights["model"])

    def get_full_state_weights(self):
        state = self.get_weights()
        state["epoch"] = self.epoch_num
        state["frame"] = self.frame
        state["actor_optimizer"] = self.actor_optimizer.state_dict()
        state["forward_optimizer"] = self.forward_optimizer.state_dict()
        state["aux_optimizer"] = self.aux_optimizer.state_dict()
        state["last_mean_rewards"] = self.last_mean_rewards
        return state

    def set_full_state_weights(self, weights, set_epoch=True):
        self.set_weights(weights)
        if set_epoch:
            self.epoch_num = weights["epoch"]
            self.frame = weights["frame"]
        self.actor_optimizer.load_state_dict(weights["actor_optimizer"])
        self.forward_optimizer.load_state_dict(weights["forward_optimizer"])
        self.aux_optimizer.load_state_dict(weights["aux_optimizer"])
        self.last_mean_rewards = weights.get("last_mean_rewards", -1000000000)
        if self.vec_env is not None:
            env_state = weights.get("env_state", None)
            self.vec_env.set_env_state(env_state)

    def restore(self, fn, set_epoch=True):
        if not os.path.exists(fn):
            raise FileNotFoundError(f"Checkpoint file not found: {fn}")
        self.set_full_state_weights(torch_ext.load_checkpoint(fn), set_epoch=set_epoch)

    def get_param(self, param_name):
        return getattr(self, param_name)

    def set_param(self, param_name, param_value):
        setattr(self, param_name, param_value)

    def rescale_actions(self, actions):
        return (actions * self.action_scale + self.action_bias).clamp(self.action_low, self.action_high)

    def preproc_obs(self, obs):
        if isinstance(obs, dict):
            obs = obs["obs"]
        return self.model.norm_obs(obs)

    def cast_obs(self, obs):
        if isinstance(obs, torch.Tensor):
            self.is_tensor_obses = True
            return obs
        if obs.dtype == np.uint8:
            return torch.ByteTensor(obs).to(self._device)
        return torch.FloatTensor(obs).to(self._device)

    def obs_to_tensors(self, obs):
        if isinstance(obs, dict):
            obs = obs["obs"]
        return {"obs": self.cast_obs(obs)}

    def preprocess_actions(self, actions):
        if not self.is_tensor_obses:
            actions = actions.cpu().numpy()
        return actions

    def env_step(self, actions):
        obs, rewards, dones, infos = self.vec_env.step(self.preprocess_actions(actions))
        if self.is_tensor_obses:
            return self.obs_to_tensors(obs), rewards.to(self._device), dones.to(self._device), infos
        return (
            torch.from_numpy(obs).to(self._device),
            torch.from_numpy(rewards).to(self._device, dtype=torch.float32),
            torch.from_numpy(dones).to(self._device),
            infos,
        )

    def env_reset(self):
        with torch.no_grad():
            obs = self.vec_env.reset()
        return self.obs_to_tensors(obs)

    def act(self, obs, sample=True):
        obs = self.preproc_obs(obs)
        z = self.model.sample_z(obs.shape[0], obs.device)
        dist = self.model.actor_dist(obs, z)
        action = dist.sample() if sample else dist.mean
        return self.rescale_actions(action)

    def _min_fb_q(self, obs, action, z):
        f1, f2 = self.model.forward_features(obs, action, z)
        q1 = (f1 * z).sum(dim=-1, keepdim=True)
        q2 = (f2 * z).sum(dim=-1, keepdim=True)
        return torch.minimum(q1, q2)

    def update_forward_backward(self, obs, action, next_obs, not_done, z):
        with torch.no_grad():
            next_action = self.rescale_actions(self.model.actor_dist(next_obs, z).sample())
            target_f1, target_f2 = self.model.target_forward_features(next_obs, next_action, z)
            target_b = self.model.backward_features(next_obs)
            target_f = target_b + not_done * self.gamma * torch.minimum(target_f1, target_f2)

        f1, f2 = self.model.forward_features(obs, action, z)
        b = self.model.backward_features(obs)
        fb_loss = nn.functional.mse_loss(f1, target_f) + nn.functional.mse_loss(f2, target_f)
        cov = b.T @ b / b.shape[0]
        eye = torch.eye(self.z_dim, device=obs.device)
        ortho_loss = (cov - eye).pow(2).sum()
        loss = fb_loss + self.ortho_coef * ortho_loss

        self.forward_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.critic_grad_clip > 0:
            params = (
                list(self.model.forward_net1.parameters())
                + list(self.model.forward_net2.parameters())
                + list(self.model.backward_net.parameters())
            )
            torch.nn.utils.clip_grad_norm_(params, self.critic_grad_clip)
        self.forward_optimizer.step()
        return fb_loss.detach(), ortho_loss.detach()

    def update_aux_critic(self, obs, action, reward, next_obs, not_done, z):
        with torch.no_grad():
            next_action = self.rescale_actions(self.model.actor_dist(next_obs, z).sample())
            target_q1, target_q2 = self.model.target_aux_q(next_obs, next_action, z)
            target_q = reward + not_done * self.gamma * torch.minimum(target_q1, target_q2)

        q1, q2 = self.model.aux_q(obs, action, z)
        aux_loss = nn.functional.mse_loss(q1, target_q) + nn.functional.mse_loss(q2, target_q)
        self.aux_optimizer.zero_grad(set_to_none=True)
        aux_loss.backward()
        if self.critic_grad_clip > 0:
            params = list(self.model.aux_critic1.parameters()) + list(self.model.aux_critic2.parameters())
            torch.nn.utils.clip_grad_norm_(params, self.critic_grad_clip)
        self.aux_optimizer.step()
        return aux_loss.detach()

    def update_actor(self, obs, z):
        frozen_modules = [
            self.model.forward_net1,
            self.model.forward_net2,
            self.model.aux_critic1,
            self.model.aux_critic2,
        ]
        for module in frozen_modules:
            for param in module.parameters():
                param.requires_grad = False

        action = self.rescale_actions(self.model.actor_dist(obs, z).rsample())
        fb_q = self._min_fb_q(obs, action, z)
        aux_q1, aux_q2 = self.model.aux_q(obs, action, z)
        aux_q = torch.minimum(aux_q1, aux_q2)
        actor_loss = -(self.fb_actor_coef * fb_q + self.aux_coef * aux_q).mean()

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        if self.actor_grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.actor.parameters(), self.actor_grad_clip)
        self.actor_optimizer.step()

        for module in frozen_modules:
            for param in module.parameters():
                param.requires_grad = True

        return actor_loss.detach(), fb_q.mean().detach(), aux_q.mean().detach()

    def update(self, step):
        obs, action, reward, next_obs, done = self.replay_buffer.sample(self.batch_size)
        not_done = (~done).float()
        obs = self.preproc_obs(obs)
        next_obs = self.preproc_obs(next_obs)
        z = self.model.sample_z(obs.shape[0], obs.device)

        fb_loss, ortho_loss = self.update_forward_backward(obs, action, next_obs, not_done, z)
        aux_loss = self.update_aux_critic(obs, action, reward, next_obs, not_done, z)
        self.update_counter += 1

        if self.update_counter % self.policy_frequency == 0:
            actor_loss, fb_q, aux_q = self.update_actor(obs, z)
        else:
            actor_loss = torch.tensor(0.0, device=self._device)
            fb_q = torch.tensor(0.0, device=self._device)
            aux_q = torch.tensor(0.0, device=self._device)

        self.model.update_targets(self.critic_tau)
        return actor_loss, fb_loss, aux_loss, ortho_loss, fb_q, aux_q

    def play_steps(self, random_exploration=False):
        total_time_start = time.perf_counter()
        total_update_time = 0
        total_time = 0
        step_time = 0.0
        losses = {"actor": [], "fb": [], "aux": [], "ortho": [], "fb_q": [], "aux_q": []}
        obs = self.obs["obs"] if isinstance(self.obs, dict) else self.obs

        for _ in range(self.num_steps_per_episode):
            self.set_eval()
            if random_exploration:
                action = torch.rand((self.num_actors, *self.env_info["action_space"].shape), device=self._device)
                action = self.action_low + (self.action_high - self.action_low) * action
            else:
                with torch.no_grad():
                    action = self.act(obs.float(), sample=True)

            step_start = time.perf_counter()
            with torch.no_grad():
                next_obs, rewards, dones, infos = self.env_step(action)
            step_end = time.perf_counter()
            total_time += step_end - step_start
            step_time += step_end - step_start

            shaped_rewards = self.rewards_shaper(rewards)
            self.current_rewards.add_(shaped_rewards)
            self.current_lengths.add_(1)
            all_done_indices = dones.nonzero(as_tuple=False)
            done_indices = all_done_indices[:: self.num_agents]
            self.game_rewards.update(self.current_rewards[done_indices])
            self.game_lengths.update(self.current_lengths[done_indices])
            self.algo_observer.process_infos(infos, done_indices)

            terminated = dones.clone()
            timeouts = None
            if self.value_bootstrap and "time_outs" in infos:
                timeouts = self.cast_obs(infos["time_outs"]).bool()
                if timeouts.any():
                    terminated[timeouts] = 0
                else:
                    timeouts = None

            not_dones = 1.0 - dones.float()
            self.current_rewards.mul_(not_dones)
            self.current_lengths.mul_(not_dones)

            next_obs_processed = next_obs["obs"] if isinstance(next_obs, dict) else next_obs
            self.obs = next_obs
            replay_next_obs = next_obs_processed
            if timeouts is not None:
                replay_next_obs = next_obs_processed.clone()
                replay_next_obs[timeouts] = obs[timeouts]

            self.replay_buffer.add(obs, action, shaped_rewards.unsqueeze(1), replay_next_obs, terminated.unsqueeze(1))
            obs = next_obs_processed

            if random_exploration:
                update_time = 0
            else:
                self.set_train()
                update_time_start = time.perf_counter()
                for _ in range(self.num_updates_per_step):
                    actor_loss, fb_loss, aux_loss, ortho_loss, fb_q, aux_q = self.update(self.epoch_num)
                    losses["actor"].append(actor_loss)
                    losses["fb"].append(fb_loss)
                    losses["aux"].append(aux_loss)
                    losses["ortho"].append(ortho_loss)
                    losses["fb_q"].append(fb_q)
                    losses["aux_q"].append(aux_q)
                update_time = time.perf_counter() - update_time_start
            total_update_time += update_time

        total_time = time.perf_counter() - total_time_start
        play_time = total_time - total_update_time
        return step_time, play_time, total_update_time, total_time, losses

    def train_epoch(self):
        return self.play_steps(self.epoch_num < self.num_warmup_steps)

    def train(self):
        self.init_tensors()
        self.algo_observer.after_init(self)
        total_time = 0
        self.obs = self.env_reset()

        while True:
            self.epoch_num += 1
            step_time, play_time, update_time, epoch_total_time, losses = self.train_epoch()
            total_time += epoch_total_time
            curr_frames = self.num_actors * self.num_steps_per_episode
            self.frame += curr_frames

            print_statistics(
                self.print_stats,
                curr_frames,
                step_time,
                play_time,
                epoch_total_time,
                self.epoch_num,
                self.max_epochs,
                self.frame,
                self.max_frames,
            )
            self.writer.add_scalar("performance/step_inference_rl_update_fps", curr_frames / epoch_total_time, self.frame)
            self.writer.add_scalar("performance/step_inference_fps", curr_frames / play_time, self.frame)
            self.writer.add_scalar("performance/step_fps", curr_frames / step_time, self.frame)
            self.writer.add_scalar("performance/rl_update_time", update_time, self.frame)

            if self.epoch_num >= self.num_warmup_steps and losses["fb"]:
                for name, values in losses.items():
                    self.writer.add_scalar(f"losses/{name}", torch_ext.mean_list(values).item(), self.frame)

            self.writer.add_scalar("info/epochs", self.epoch_num, self.frame)
            self.algo_observer.after_print_stats(self.frame, self.epoch_num, total_time)

            if self.game_rewards.current_size > 0:
                mean_rewards = self.game_rewards.get_mean()
                mean_lengths = self.game_lengths.get_mean()
                self.writer.add_scalar("rewards/step", mean_rewards, self.frame)
                self.writer.add_scalar("episode_lengths/step", mean_lengths, self.frame)
                checkpoint_name = self.config["name"] + "_ep_" + str(self.epoch_num) + "_rew_" + str(mean_rewards)

                should_exit = False
                if self.save_freq > 0 and self.epoch_num % self.save_freq == 0:
                    self.save(os.path.join(self.nn_dir, "last_" + checkpoint_name))
                if mean_rewards > self.last_mean_rewards and self.epoch_num >= self.save_best_after:
                    self.last_mean_rewards = mean_rewards
                    self.save(os.path.join(self.nn_dir, self.config["name"]))
                    if self.last_mean_rewards > self.config.get("score_to_win", float("inf")):
                        self.save(os.path.join(self.nn_dir, checkpoint_name))
                        should_exit = True
                if self.epoch_num >= self.max_epochs and self.max_epochs != -1:
                    self.save(os.path.join(self.nn_dir, "last_" + checkpoint_name))
                    should_exit = True
                if self.frame >= self.max_frames and self.max_frames != -1:
                    self.save(os.path.join(self.nn_dir, "last_" + self.config["name"] + "_frame_" + str(self.frame)))
                    should_exit = True
                if should_exit:
                    return self.last_mean_rewards, self.epoch_num


class FBPlayer(BasePlayer):
    def load_networks(self, params):
        pass

    def __init__(self, params):
        BasePlayer.__init__(self, params)
        self.actions_num = self.action_space.shape[0]
        self.actions_low = torch.from_numpy(self.action_space.low.copy()).float().to(self.device)
        self.actions_high = torch.from_numpy(self.action_space.high.copy()).float().to(self.device)
        self.z_dim = self.config.get("z_dim", self.observation_space.shape[0])
        network_cfg = params.get("network", {})
        mlp_cfg = network_cfg.get("mlp", {})
        self.normalize_input = self.config.get("normalize_input", False)
        self.model = FBModel(
            obs_dim=self.observation_space.shape[0],
            action_dim=self.actions_num,
            z_dim=self.z_dim,
            units=mlp_cfg.get("units", [256, 256]),
            activation=mlp_cfg.get("activation", "elu"),
            normalize_input=self.normalize_input,
            log_std_bounds=network_cfg.get("log_std_bounds", [-5, 2]),
        ).to(self.device)
        self.model.eval()
        self.is_rnn = False

    def restore(self, fn):
        checkpoint = torch_ext.load_checkpoint(fn)
        self.model.load_state_dict(checkpoint["model"])

    def get_action(self, obs, is_deterministic=False):
        if not self.has_batch_dimension:
            obs = unsqueeze_obs(obs)
        obs = self.model.norm_obs(obs)
        z = self.model.sample_z(obs.shape[0], obs.device)
        dist = self.model.actor_dist(obs, z)
        action = dist.mean if is_deterministic else dist.sample()
        d = (self.actions_high - self.actions_low) / 2.0
        m = (self.actions_high + self.actions_low) / 2.0
        action = (action * d + m).clamp(self.actions_low, self.actions_high)
        if not self.has_batch_dimension:
            action = torch.squeeze(action.detach())
        return action

    def reset(self):
        pass
