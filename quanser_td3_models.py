import collections
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

CURRENT_PATH = os.path.dirname(os.path.realpath(__file__))
MODEL_DIR = os.path.join(CURRENT_PATH, "models")
if not os.path.exists(MODEL_DIR):
    os.mkdir(MODEL_DIR)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Actor(nn.Module):
    def __init__(
        self,
        n_features: int = 3,
        n_actions: int = 1,
        exploration_noise_std: float = 0.5,
        exploration_noise_theta: float = 0.15,
        exploration_noise_dt: float = 0.006,
    ):
        super().__init__()
        self.n_actions = n_actions
        self.exploration_noise_std = exploration_noise_std
        self.exploration_noise_theta = exploration_noise_theta
        self.exploration_noise_dt = exploration_noise_dt
        self.ou_noise_state = np.zeros(shape=(n_actions,), dtype=np.float32)
        self.fc1 = nn.Linear(n_features, 128)
        self.fc2 = nn.Linear(128, 128)
        self.out = nn.Linear(128, n_actions)
        self.to(DEVICE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(x, np.ndarray):
            x = torch.tensor(x, dtype=torch.float32, device=DEVICE)
        elif isinstance(x, torch.Tensor):
            x = x.to(DEVICE)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.out(x))

    def reset_noise(self) -> None:
        self.ou_noise_state = np.zeros(shape=(self.n_actions,), dtype=np.float32)

    def _sample_ou_noise(self) -> np.ndarray:
        noise_dx = (
            self.exploration_noise_theta * -self.ou_noise_state * self.exploration_noise_dt
            + self.exploration_noise_std
            * np.sqrt(self.exploration_noise_dt)
            * np.random.normal(size=self.n_actions)
        )
        self.ou_noise_state = self.ou_noise_state + noise_dx
        return self.ou_noise_state

    def get_warmup_action(self) -> np.ndarray:
        return np.clip(self._sample_ou_noise(), a_min=-1.0, a_max=1.0)

    def get_action(self, x: torch.Tensor, exploration: bool = True) -> np.ndarray:
        mu_v = self.forward(x)
        action = mu_v.detach().cpu().numpy()

        if exploration:
            action = action + self._sample_ou_noise()

        return np.clip(action, a_min=-1.0, a_max=1.0)


class TwinQCritic(nn.Module):
    def __init__(self, n_features: int = 3, n_actions: int = 1):
        super().__init__()

        self.q1_fc1 = nn.Linear(n_features, 128)
        self.q1_fc2 = nn.Linear(128 + n_actions, 128)
        self.q1_fc3 = nn.Linear(128, 1)

        self.q2_fc1 = nn.Linear(n_features, 128)
        self.q2_fc2 = nn.Linear(128 + n_actions, 128)
        self.q2_fc3 = nn.Linear(128, 1)
        self.to(DEVICE)

    def forward(self, x, action) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(x, np.ndarray):
            x = torch.tensor(x, dtype=torch.float32, device=DEVICE)
        elif isinstance(x, torch.Tensor):
            x = x.to(DEVICE)
        if isinstance(action, np.ndarray):
            action = torch.tensor(action, dtype=torch.float32, device=DEVICE)
        elif isinstance(action, torch.Tensor):
            action = action.to(DEVICE)

        q1 = F.relu(self.q1_fc1(x))
        q1 = torch.cat([q1, action], dim=-1)
        q1 = F.relu(self.q1_fc2(q1))
        q1 = self.q1_fc3(q1)

        q2 = F.relu(self.q2_fc1(x))
        q2 = torch.cat([q2, action], dim=-1)
        q2 = F.relu(self.q2_fc2(q2))
        q2 = self.q2_fc3(q2)

        return q1, q2

    def q1_value(self, x, action) -> torch.Tensor:
        if isinstance(x, np.ndarray):
            x = torch.tensor(x, dtype=torch.float32, device=DEVICE)
        elif isinstance(x, torch.Tensor):
            x = x.to(DEVICE)
        if isinstance(action, np.ndarray):
            action = torch.tensor(action, dtype=torch.float32, device=DEVICE)
        elif isinstance(action, torch.Tensor):
            action = action.to(DEVICE)

        q1 = F.relu(self.q1_fc1(x))
        q1 = torch.cat([q1, action], dim=-1)
        q1 = F.relu(self.q1_fc2(q1))
        return self.q1_fc3(q1)


Transition = collections.namedtuple(
    typename="Transition",
    field_names=["observation", "action", "next_observation", "reward", "done"],
)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = collections.deque(maxlen=capacity)

    def size(self) -> int:
        return len(self.buffer)

    def append(self, transition: Transition) -> None:
        self.buffer.append(transition)

    def clear(self) -> None:
        self.buffer.clear()

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        indices = np.random.choice(len(self.buffer), size=batch_size, replace=False)
        observations, actions, next_observations, rewards, dones = zip(*[self.buffer[idx] for idx in indices])

        observations = np.array(observations)
        next_observations = np.array(next_observations)
        actions = np.array(actions)
        actions = np.expand_dims(actions, axis=-1) if actions.ndim == 1 else actions
        rewards = np.array(rewards)
        rewards = np.expand_dims(rewards, axis=-1) if rewards.ndim == 1 else rewards
        dones = np.array(dones, dtype=bool)

        observations = torch.tensor(observations, dtype=torch.float32, device=DEVICE)
        actions = torch.tensor(actions, dtype=torch.float32, device=DEVICE)
        next_observations = torch.tensor(next_observations, dtype=torch.float32, device=DEVICE)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=DEVICE)
        dones = torch.tensor(dones, dtype=torch.bool, device=DEVICE)

        return observations, actions, next_observations, rewards, dones
