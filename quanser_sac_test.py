import os
import sys
from array import array
from pathlib import Path

import torch
from quanser.hardware import HIL

from quanser_env import QuanserEnv

LINK_RL_ROOT = Path(__file__).resolve().parents[2]
if str(LINK_RL_ROOT) not in sys.path:
    sys.path.insert(0, str(LINK_RL_ROOT))

from _01_code._15_SAC._01_sac.a_sac_models import MODEL_DIR, GaussianPolicy


def test(env: QuanserEnv, policy: GaussianPolicy, num_episodes: int) -> None:
    for i in range(num_episodes):
        episode_reward = 0

        observation = env.reset()

        episode_steps = 0

        done = False

        while not done:
            episode_steps += 1
            action = policy.get_action(observation, exploration=False)

            next_observation, reward, terminated, truncated, _ = env.step(action)

            episode_reward += reward
            observation = next_observation
            done = terminated or truncated

        print("[EPISODE: {0}] EPISODE_STEPS: {1:3d}, EPISODE REWARD: {2:4.1f}".format(i, episode_steps, episode_reward))


def main_play(num_episodes: int) -> None:
    env_name = "QuanserQubeServo3-v0"
    card = HIL("qube_servo3_usb", "0")
    try:
        env = QuanserEnv(card)

        policy = GaussianPolicy(n_features=env.observation_space.shape[0], n_actions=env.action_space.shape[0], action_space=env.action_space)
        model_params = torch.load(os.path.join(MODEL_DIR, "sac_{0}_latest.pth".format(env_name)), weights_only=True)
        policy.load_state_dict(model_params)
        policy.eval()

        test(env, policy, num_episodes=num_episodes)
    finally:
        try:
            card.write_pwm(array('I', [0]), 1, array('d', [0.0]))
            card.write_digital(array('I', [0]), 1, array('I', [0]))
        finally:
            card.close()


if __name__ == "__main__":
    NUM_EPISODES = 3

    main_play(num_episodes=NUM_EPISODES)
