"""Tests for the Booster K1 skateboarding task."""

from types import SimpleNamespace

import torch

import mjlab.tasks  # noqa: F401
from mjlab.sensor import ContactSensorCfg
from mjlab.tasks.skate.mdp.rewards import _cmd_world_xy, any_foot_near_ground
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz


def test_k1_skate_task_registration() -> None:
  cfg = load_env_cfg("Mjlab-Skate-Flat-Booster-K1")

  assert cfg.scene.terrain is not None
  assert cfg.scene.terrain.terrain_type == "plane"
  assert cfg.scene.terrain.terrain_generator is None


def test_k1_skate_uses_board_velocity_command() -> None:
  cfg = load_env_cfg("Mjlab-Skate-Flat-Booster-K1")

  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  assert twist.entity_name == "transport_roller"
  assert twist.rel_world_envs == 1.0


def test_k1_skate_has_required_contact_sensors() -> None:
  cfg = load_env_cfg("Mjlab-Skate-Flat-Booster-K1")

  assert cfg.scene.sensors is not None
  sensors = {
    sensor.name: sensor for sensor in cfg.scene.sensors if isinstance(sensor, ContactSensorCfg)
  }
  assert "feet_ground_contact" in sensors
  assert "feet_on_board" in sensors


def test_cmd_world_xy_uses_command_entity_frame() -> None:
  board_quat = quat_from_euler_xyz(
    torch.zeros(1), torch.zeros(1), torch.tensor([torch.pi / 2])
  )
  robot_quat = quat_from_euler_xyz(
    torch.zeros(1), torch.zeros(1), torch.zeros(1)
  )

  class FakeCommandManager:
    def get_command(self, name: str) -> torch.Tensor:
      assert name == "twist"
      return torch.tensor([[1.0, 0.0, 0.0]])

    def get_term(self, name: str):
      assert name == "twist"
      return SimpleNamespace(cfg=SimpleNamespace(entity_name="transport_roller"))

  env = SimpleNamespace(
    command_manager=FakeCommandManager(),
    scene={
      "transport_roller": SimpleNamespace(
        data=SimpleNamespace(root_link_quat_w=board_quat)
      ),
      "robot": SimpleNamespace(data=SimpleNamespace(root_link_quat_w=robot_quat)),
    },
  )

  cmd_w = _cmd_world_xy(env, "twist", env.scene["robot"])
  assert torch.allclose(cmd_w, torch.tensor([[0.0, 1.0]]), atol=1e-5)


def test_any_foot_near_ground_ignores_on_board_foot_height() -> None:
  foot_pos_w = torch.tensor(
    [
      [
        [0.00, 0.00, 0.158],  # on-board foot body origin
        [0.00, 0.30, 0.300],  # off-board foot lifted beside the board
      ]
    ]
  )
  board_pos_w = torch.tensor([[0.0, 0.0, 0.111]])
  board_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

  env = SimpleNamespace(
    scene={
      "robot": SimpleNamespace(data=SimpleNamespace(body_link_pos_w=foot_pos_w)),
      "transport_roller": SimpleNamespace(
        data=SimpleNamespace(
          root_link_pos_w=board_pos_w,
          root_link_quat_w=board_quat_w,
        )
      ),
    }
  )
  asset_cfg = SimpleNamespace(name="robot", body_ids=[0, 1])

  reward = any_foot_near_ground(env, asset_cfg, std=0.20)
  expected = torch.exp(-torch.tensor([0.30**2]) / 0.20**2)
  assert torch.allclose(reward, expected, atol=1e-5)
