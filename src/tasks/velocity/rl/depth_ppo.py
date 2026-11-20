"""Preserve depth observations and instrument the upstream PPO update."""

import math

import torch
from rsl_rl.algorithms import PPO


def _gradient_norm(parameters, device):
    norms = [p.grad.detach().norm() for p in parameters if p.grad is not None]
    return torch.stack(norms).norm() if norms else torch.zeros((), device=device)


class StairsDepthPPO(PPO):
    """Keep online and replay depth on the same scale and record PPO metrics."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # RolloutStorage defaults to float32. Copying uint8 pixels into it changes
        # the dtype without changing their scale, bypassing the CNN's /255 branch.
        observations = self.storage.observations
        observations["depth_image"] = torch.empty_like(observations["depth_image"], dtype=torch.uint8)
        self._terrain_sums = {}
        self._terrain_episode_count = 0

    def process_env_step(self, obs, rewards, dones, extras):
        super().process_env_step(obs, rewards, dones, extras)
        # The upstream logger only considers keys present on the first rollout step.
        log = extras.get("log", {})
        prefix = "CurriculumDiagnostics/"
        episode_count = log.pop(prefix + "episode_count", 0)
        if episode_count:
            for key in tuple(log):
                if key.startswith(prefix):
                    name = "terrain_" + key.removeprefix(prefix)
                    self._terrain_sums[name] = self._terrain_sums.get(name, 0.0) + log.pop(key) * episode_count
            self._terrain_episode_count += episode_count

    @torch.no_grad()
    def _policy_metrics(self, obs, actions, old_log_prob, old_params):
        actor = self.get_policy()
        latent = actor.get_latent(obs)
        # Evaluate the distribution without sampling actions or consuming RNG.
        actor.distribution.update(actor.mlp(latent))
        kl = actor.get_kl_divergence(old_params, actor.output_distribution_params)
        ratio = (actor.get_output_log_prob(actions) - old_log_prob).exp()
        outside = (ratio < 1.0 - self.clip_param) | (ratio > 1.0 + self.clip_param)
        proprioception, features = latent.split(
            (actor.obs_dim, actor.cnns["depth_image"].output_dim), dim=-1
        )
        return {
            "kl": kl.mean(),
            "clip_fraction": outside.float().mean(),
            "feature_mean": features.mean(),
            "feature_std_across_samples": features.std(dim=0, unbiased=False).mean(),
            "feature_zero_fraction": (features == 0).float().mean(),
            "feature_rms": features.square().mean().sqrt(),
            "proprioception_rms": proprioception.square().mean().sqrt(),
            "action_mean_rms": actor.output_mean.square().mean().sqrt(),
            "action_std": actor.output_std.mean(),
            "action_std_min": actor.output_std.min(),
        }

    def update(self):
        storage = self.storage
        actor = self.get_policy()
        encoder = actor.cnns["depth_image"]
        sample_count = math.prod(storage.observations.batch_size)
        if storage.distribution_params is None:
            raise RuntimeError("PPO diagnostics require a completed rollout.")
        with torch.no_grad():
            indices = torch.arange(min(512, sample_count), device=self.device)
            indices = indices * sample_count // len(indices)
            obs = storage.observations.flatten(0, 1)[indices]
            actions = storage.actions.flatten(0, 1)[indices]
            old_log_prob = storage.actions_log_prob.flatten(0, 1)[indices, 0]
            old_params = tuple(p.flatten(0, 1)[indices] for p in storage.distribution_params)
            before = self._policy_metrics(obs, actions, old_log_prob, old_params)
            returns = storage.returns.flatten(0, 1)[indices]
            values = storage.values.flatten(0, 1)[indices]
            return_variance = returns.var(unbiased=False)
            explained_variance = 1.0 - (returns - values).var(unbiased=False) / return_variance.clamp_min(1e-8)
            depth = obs["depth_image"].float() / 255.0

        gradient_norms = []
        learning_rates = []

        def record_step(optimizer, _args, _kwargs):
            gradient_norms.append(torch.stack((
                _gradient_norm(encoder.parameters(), self.device),
                _gradient_norm((encoder.frame_cnn[0].weight,), self.device),
                _gradient_norm(actor.parameters(), self.device),
                _gradient_norm(self._raw_critic.parameters(), self.device),
            )))
            learning_rates.append(optimizer.param_groups[0]["lr"])

        hook = self.optimizer.register_step_pre_hook(record_step)
        try:
            losses = super().update()
        finally:
            hook.remove()

        after = self._policy_metrics(obs, actions, old_log_prob, old_params)
        metrics = {
            "pre_update_kl": before["kl"],
            "pre_update_clip_fraction": before["clip_fraction"],
            **after,
            "depth_mean": depth.mean(),
            "depth_std_across_samples": depth.std(dim=0, unbiased=False).mean(),
            "critic_explained_variance": explained_variance,
            "return_variance": return_variance,
        }
        if gradient_norms:
            names = ("cnn", "first_conv_weight", "actor", "critic")
            means = torch.stack(gradient_norms).mean(dim=0)
            for name, mean in zip(names, means, strict=True):
                metrics[f"{name}_grad_norm_post_clip"] = mean
        if self._terrain_episode_count:
            metrics.update({
                name: total / self._terrain_episode_count for name, total in self._terrain_sums.items()
            })
            losses["diagnostics/terrain_ended_episodes"] = self._terrain_episode_count
            self._terrain_sums.clear()
            self._terrain_episode_count = 0
        values = torch.stack(tuple(metrics.values())).tolist()
        losses.update({f"diagnostics/{key}": val for key, val in zip(metrics, values, strict=True)})
        if learning_rates:
            losses["diagnostics/lr_min"] = min(learning_rates)
            losses["diagnostics/lr_max"] = max(learning_rates)
        return losses
