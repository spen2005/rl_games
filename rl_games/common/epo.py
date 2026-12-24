"""Evolutionary Policy Optimization (EPO, arXiv:2503.19037) population manager.

EPO couples a latent-conditioned population of policies (shared backbone + per-block
learnable latent vector ``extra_params`` and optional per-block ``sigma``) with:
  1. Leader-follower off-policy experience sharing (block ``num_blocks - 1`` is the
     zero-intrinsic-reward master/leader policy amortized over all followers).
  2. Periodic evolutionary selection, crossover, and Gaussian mutation of the latent
     vectors (and optional action stds) of the lowest-fitness follower blocks, performed
     in-place so the optimizer keeps tracking the parameter tensors while resetting
     Adam momentum states only for replaced rows.
"""

from __future__ import annotations

import torch
import torch.distributed as dist


def _reset_adam_rows(optimizer, param: torch.nn.Parameter, row_indices: list[int]) -> None:
    """Zero Adam first/second moment estimates for evolved latent rows."""
    if optimizer is None or param is None or not row_indices:
        return
    state = optimizer.state.get(param)
    if not state:
        return
    idx = torch.as_tensor(row_indices, dtype=torch.long, device=param.device)
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        buf = state.get(key)
        if isinstance(buf, torch.Tensor) and buf.ndim >= 1 and buf.shape[0] == param.shape[0]:
            buf.index_fill_(0, idx, 0.0)


class EPOPopulationManager:
    """Tracks per-block fitness and evolves latent policy embeddings in-place."""

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        device: torch.device | str,
        config: dict | None = None,
    ):
        if num_blocks < 3:
            raise ValueError(
                f"EPO requires at least 3 population blocks (2+ followers + 1 master), got {num_blocks}"
            )
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.master_idx = self.num_blocks - 1
        self.device = torch.device(device)

        cfg = dict(config or {})
        self.warmup_frames = int(cfg.get("warmup_frames", 5_000_000))
        self.warmup_epochs = int(cfg.get("warmup_epochs", 0))
        self.interval_frames = int(cfg.get("interval_frames", 5_000_000))
        self.interval_epochs = int(cfg.get("interval_epochs", 0))
        self.replace_fraction = float(cfg.get("replace_fraction", 0.25))
        self.elite_fraction = float(cfg.get("elite_fraction", 0.5))
        self.mutation_std = float(cfg.get("mutation_std", 0.1))
        self.crossover_alpha = float(cfg.get("crossover_alpha", 0.5))
        self.evolve_sigma = bool(cfg.get("evolve_sigma", True))
        self.evolve_central_critic = bool(cfg.get("evolve_central_critic", True))
        self.include_master_as_parent = bool(cfg.get("include_master_as_parent", False))
        self.min_episodes_per_block = int(cfg.get("min_episodes_per_block", 1))
        self.fitness_window = int(cfg.get("fitness_window", 128))
        self.fitness_key = cfg.get("fitness_key", "true_objective")

        self.fitness_buf = torch.zeros(
            (self.num_blocks, self.fitness_window), dtype=torch.float32, device=self.device
        )
        self.fitness_counts = torch.zeros(self.num_blocks, dtype=torch.long, device=self.device)
        self.fitness_ptrs = torch.zeros(self.num_blocks, dtype=torch.long, device=self.device)

        self.last_evolve_frame = 0
        self.last_evolve_epoch = 0
        self.num_evolutions = 0

    def update_from_dones(
        self,
        env_done_indices: torch.Tensor,
        episode_returns: torch.Tensor,
        infos: dict | None = None,
    ) -> None:
        """Record completed episode fitness per population block."""
        if env_done_indices is None or env_done_indices.numel() == 0:
            return
        done_ids = env_done_indices.reshape(-1).to(self.device, dtype=torch.long)
        if done_ids.numel() == 0:
            return

        fitness_vals = None
        if isinstance(infos, dict) and self.fitness_key and self.fitness_key in infos:
            candidate = infos[self.fitness_key]
            if isinstance(candidate, torch.Tensor) and candidate.ndim >= 1:
                if candidate.shape[0] == self.num_blocks * self.block_size:
                    fitness_vals = candidate.to(self.device, dtype=torch.float32).reshape(-1)[done_ids]
            elif hasattr(candidate, "__len__") and len(candidate) == self.num_blocks * self.block_size:
                fitness_vals = torch.as_tensor(candidate, dtype=torch.float32, device=self.device).reshape(-1)[done_ids]

        if fitness_vals is None:
            ret = episode_returns.to(self.device, dtype=torch.float32)
            if ret.ndim == 2:
                ret = ret[:, 0]
            fitness_vals = ret[done_ids]

        block_ids = torch.div(done_ids, self.block_size, rounding_mode="floor")
        for b in torch.unique(block_ids).tolist():
            if b < 0 or b >= self.num_blocks:
                continue
            vals = fitness_vals[block_ids == b]
            n = vals.numel()
            if n == 0:
                continue
            if n >= self.fitness_window:
                self.fitness_buf[b].copy_(vals[-self.fitness_window :])
                self.fitness_counts[b] = self.fitness_window
                self.fitness_ptrs[b] = 0
            else:
                ptr = int(self.fitness_ptrs[b].item())
                end = ptr + n
                if end <= self.fitness_window:
                    self.fitness_buf[b, ptr:end] = vals
                else:
                    first = self.fitness_window - ptr
                    self.fitness_buf[b, ptr:] = vals[:first]
                    self.fitness_buf[b, : n - first] = vals[first:]
                self.fitness_ptrs[b] = end % self.fitness_window
                self.fitness_counts[b] = min(int(self.fitness_counts[b].item()) + n, self.fitness_window)

    def get_block_fitness(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mean_fitness[num_blocks], valid_counts[num_blocks])."""
        means = torch.full((self.num_blocks,), float("-inf"), dtype=torch.float32, device=self.device)
        for b in range(self.num_blocks):
            c = int(self.fitness_counts[b].item())
            if c > 0:
                means[b] = self.fitness_buf[b, :c].mean()
        return means, self.fitness_counts

    def _should_evolve(self, frame: int, epoch: int) -> bool:
        if frame < self.warmup_frames or epoch < self.warmup_epochs:
            return False
        if self.interval_epochs > 0:
            if (epoch - self.last_evolve_epoch) < self.interval_epochs:
                return False
        elif self.interval_frames > 0:
            if (frame - self.last_evolve_frame) < self.interval_frames:
                return False
        follower_counts = self.fitness_counts[: self.master_idx]
        if int(follower_counts.min().item()) < self.min_episodes_per_block:
            return False
        return True

    def maybe_evolve(
        self,
        frame: int,
        epoch: int,
        actor_network,
        actor_optimizer=None,
        central_critic_network=None,
        central_critic_optimizer=None,
        multi_gpu: bool = False,
        global_rank: int = 0,
        writer=None,
    ) -> dict | None:
        """Perform an EPO generation step if due; returns summary dict or None."""
        means, counts = self.get_block_fitness()

        # In multi-GPU mode, average block fitness across ranks before deciding
        if multi_gpu and dist.is_initialized():
            valid_mask = (counts > 0).to(torch.float32)
            safe_means = torch.where(counts > 0, means, torch.zeros_like(means))
            dist.all_reduce(safe_means, op=dist.ReduceOp.SUM)
            dist.all_reduce(valid_mask, op=dist.ReduceOp.SUM)
            means = torch.where(valid_mask > 0, safe_means / valid_mask.clamp(min=1.0), means)
            reduced_counts = counts.clone()
            dist.all_reduce(reduced_counts, op=dist.ReduceOp.SUM)
        else:
            reduced_counts = counts

        should_run = self._should_evolve(frame, epoch)
        if multi_gpu and dist.is_initialized():
            flag = torch.tensor([1 if should_run else 0], dtype=torch.int32, device=self.device)
            dist.broadcast(flag, src=0)
            should_run = bool(flag.item())

        if not should_run:
            return None

        num_followers = self.num_blocks - 1
        follower_fitness = means[:num_followers]
        # Rank followers descending by fitness
        ranked = torch.argsort(follower_fitness, descending=True).tolist()

        replace_count = max(1, min(num_followers - 1, int(round(num_followers * self.replace_fraction))))
        elite_count = max(2 if num_followers >= 2 else 1, int(round(num_followers * self.elite_fraction)))
        elite_count = min(elite_count, num_followers - replace_count)
        if elite_count < 1:
            elite_count = 1

        elites = list(ranked[:elite_count])
        if self.include_master_as_parent and int(reduced_counts[self.master_idx].item()) > 0:
            elites.append(self.master_idx)
        worst = list(ranked[-replace_count:])

        replacements: list[tuple[int, int, int]] = []
        if not multi_gpu or global_rank == 0:
            with torch.no_grad():
                for child_idx in worst:
                    if len(elites) >= 2:
                        perm = torch.randperm(len(elites)).tolist()
                        p1, p2 = elites[perm[0]], elites[perm[1]]
                    else:
                        p1 = p2 = elites[0]
                    replacements.append((child_idx, p1, p2))
                    actor_network.evolve_extra_params(
                        child_idx=child_idx,
                        parent1_idx=p1,
                        parent2_idx=p2,
                        mutation_std=self.mutation_std,
                        crossover_alpha=self.crossover_alpha,
                        evolve_sigma=self.evolve_sigma,
                    )
                    if (
                        self.evolve_central_critic
                        and central_critic_network is not None
                        and hasattr(central_critic_network, "evolve_extra_params")
                        and getattr(central_critic_network, "net_type", None) == "extra_param"
                    ):
                        central_critic_network.evolve_extra_params(
                            child_idx=child_idx,
                            parent1_idx=p1,
                            parent2_idx=p2,
                            mutation_std=0.0,
                            crossover_alpha=self.crossover_alpha,
                            evolve_sigma=False,
                        )

        if multi_gpu and dist.is_initialized():
            dist.broadcast(actor_network.extra_params.data, src=0)
            if self.evolve_sigma and getattr(actor_network, "fixed_sigma", None) == "coef_cond":
                dist.broadcast(actor_network.sigma.data, src=0)
            if (
                self.evolve_central_critic
                and central_critic_network is not None
                and hasattr(central_critic_network, "extra_params")
            ):
                dist.broadcast(central_critic_network.extra_params.data, src=0)

        # Reset Adam state for replaced rows on every rank
        _reset_adam_rows(actor_optimizer, getattr(actor_network, "extra_params", None), worst)
        if self.evolve_sigma and getattr(actor_network, "fixed_sigma", None) == "coef_cond":
            _reset_adam_rows(actor_optimizer, getattr(actor_network, "sigma", None), worst)
        if (
            self.evolve_central_critic
            and central_critic_network is not None
            and hasattr(central_critic_network, "extra_params")
        ):
            _reset_adam_rows(central_critic_optimizer, central_critic_network.extra_params, worst)

        # Reset fitness buffers for newly spawned offspring so they are judged cleanly
        for child_idx in worst:
            self.fitness_counts[child_idx] = 0
            self.fitness_ptrs[child_idx] = 0
            self.fitness_buf[child_idx].zero_()

        self.last_evolve_frame = frame
        self.last_evolve_epoch = epoch
        self.num_evolutions += 1

        summary = {
            "generation": self.num_evolutions,
            "best_fitness": float(follower_fitness.max().item()),
            "mean_fitness": float(follower_fitness.mean().item()),
            "worst_fitness": float(follower_fitness.min().item()),
            "master_fitness": float(means[self.master_idx].item())
            if int(reduced_counts[self.master_idx].item()) > 0
            else float("nan"),
            "replaced": worst,
            "elites": elites,
            "replacements": replacements,
            "latent_std": float(actor_network.extra_params.detach().std().item()),
        }

        if writer is not None and global_rank == 0:
            writer.add_scalar("epo/best_fitness", summary["best_fitness"], frame)
            writer.add_scalar("epo/mean_fitness", summary["mean_fitness"], frame)
            writer.add_scalar("epo/worst_fitness", summary["worst_fitness"], frame)
            if summary["master_fitness"] == summary["master_fitness"]:
                writer.add_scalar("epo/master_fitness", summary["master_fitness"], frame)
            writer.add_scalar("epo/num_evolutions", self.num_evolutions, frame)
            writer.add_scalar("epo/latent_std", summary["latent_std"], frame)

        return summary

    def state_dict(self) -> dict:
        return {
            "fitness_buf": self.fitness_buf.detach().cpu(),
            "fitness_counts": self.fitness_counts.detach().cpu(),
            "fitness_ptrs": self.fitness_ptrs.detach().cpu(),
            "last_evolve_frame": self.last_evolve_frame,
            "last_evolve_epoch": self.last_evolve_epoch,
            "num_evolutions": self.num_evolutions,
        }

    def load_state_dict(self, state: dict) -> None:
        if not state:
            return
        self.fitness_buf.copy_(state["fitness_buf"].to(self.device))
        self.fitness_counts.copy_(state["fitness_counts"].to(self.device))
        self.fitness_ptrs.copy_(state["fitness_ptrs"].to(self.device))
        self.last_evolve_frame = int(state.get("last_evolve_frame", 0))
        self.last_evolve_epoch = int(state.get("last_evolve_epoch", 0))
        self.num_evolutions = int(state.get("num_evolutions", 0))
