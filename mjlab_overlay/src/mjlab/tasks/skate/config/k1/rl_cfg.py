"""RL configuration for Booster K1 skateboarding."""

import os

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def _env_float(name: str, default: float) -> float:
  value = os.environ.get(name)
  if value is None or value == "":
    return default
  try:
    return float(value)
  except ValueError as exc:
    raise ValueError(f"{name} must be a float, got {value!r}") from exc


def booster_k1_skate_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create the PPO runner config for K1 skateboarding."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      # "log" parameterizes as log(std); std = exp(param) so it stays
      # strictly positive. Prior "scalar" run (2026-04-18_20-43-52)
      # crashed at iter 52 with "normal expects all elements of std >= 0.0"
      # — gradient pushed a scalar-std element negative.
      init_noise_std=1.0,
      noise_std_type="log",
      stochastic=True,
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      stochastic=False,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=8,
      learning_rate=_env_float("SKATE_LEARNING_RATE", 1.0e-3),
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="k1_skate",
    save_interval=200,
    num_steps_per_env=24,
    max_iterations=40_000,
  )
