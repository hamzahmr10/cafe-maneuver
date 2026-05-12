"""
RLlib custom agent implementation for SMARTS (CAFE Maneuvers project).

Uses PyTorch for model definition and inference. Implements a fully connected
policy network trained with PPO for autonomous lane-change and speed control.

Authors: Hamza Irshad, Wassi Haider Kabir, Ashraf Fatima

Action Space:
- Continuous: target_speed -> [0, 50] m/s
- Discrete: lane_change -> {0: right, 1: keep, 2: left}

Observation Space:
- distance_from_center: Lateral deviation from lane center
- angle_error: Ego heading relative to the closest waypoint
- speed: Ego vehicle speed
- steering: Ego steering angle
- ego_ttc: Time-to-collision in each adjacent lane
- ego_lane_dist: Closest neighboring vehicle distance per lane
"""

from pathlib import Path

import gymnasium as gym
import numpy as np

# Ray RLlib
from ray.rllib.models import ModelCatalog
from ray.rllib.models.torch.fcnet import FullyConnectedNetwork
from ray.rllib.utils import try_import_torch
from ray.rllib.utils.typing import ModelConfigDict

# SMARTS
from smarts.core.agent import Agent
from smarts.core.agent_interface import AgentInterface, AgentType
from smarts.zoo.agent_spec import AgentSpec

from hiway_env.custom_obs import observation_adapter

torch, nn = try_import_torch()


def obs_adapter(agent_observation, /):
    return gym.spaces.utils.flatten(
        OBSERVATION_SPACE, observation_adapter.transform(agent_observation)
    )


# ACTION_SPACE
ACTION_SPACE = gym.spaces.Tuple(
    (
        gym.spaces.Box(low=0, high=50, shape=(), dtype=float),
        gym.spaces.Box(low=0, high=2, shape=(), dtype=int),
    )
)

# OBSERVATION_SPACE
OBSERVATION_SPACE = gym.spaces.Dict(
    {
        "distance_from_center": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(1,)),
        "angle_error": gym.spaces.Box(low=-np.pi, high=np.pi, shape=(1,)),
        "speed": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(1,)),
        "steering": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(1,)),
        "ego_lane_dist": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(3,)),
        "ego_ttc": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(3,)),
    }
)

# FLATTENED_OBSERVATION_SPACE
FLATTENED_OBSERVATION_SPACE = gym.spaces.utils.flatten_space(OBSERVATION_SPACE)


# Custom Model
class TrainingModel(FullyConnectedNetwork):
    NAME = "FullyConnectedNetwork"

    def __init__(
        self,
        obs_space,
        action_space,
        num_outputs: int,
        model_config: ModelConfigDict,
        name: str,
    ):
        super().__init__(obs_space, action_space, num_outputs, model_config, name)

    def forward(self, input_dict, state, seq_lens):
        return super().forward(input_dict, state, seq_lens)


# Register the custom model
ModelCatalog.register_custom_model(TrainingModel.NAME, TrainingModel)


class RLlibTorchSavedModelAgent(Agent):
    def __init__(self, path_to_model, observation_space, policy_name: str = "default_policy"):
        path_to_model = Path(path_to_model)  # Ensure path is a Path object
        if not path_to_model.exists():
            raise FileNotFoundError(f"Model file not found: {path_to_model}")
        self._prep = ModelCatalog.get_preprocessor_for_space(observation_space)
        self._model = torch.load(path_to_model, weights_only=False)
        self._model.eval()

    def act(self, obs):
        obs = self._prep.transform(obs)
        obs_tensor = torch.tensor([obs], dtype=torch.float32)
        with torch.no_grad():
            action_tensor = self._model(obs_tensor)
        action = action_tensor.numpy()[0]
        return action


rllib_agent = {
    "agent_spec": AgentSpec(
        interface=AgentInterface.from_type(
            AgentType.LanerWithSpeed,
            neighborhood_vehicle_states=True,
            max_episode_steps=100,
        ),
        agent_params={
            "path_to_model": Path(__file__).resolve().parent / "model.pt",
            "observation_space": FLATTENED_OBSERVATION_SPACE,
        },
        agent_builder=RLlibTorchSavedModelAgent,
        observation_adapter=obs_adapter,
        # action_adapter=action_adapter,
    ),
    "observation_space": FLATTENED_OBSERVATION_SPACE,
    "action_space": ACTION_SPACE,
}
