import os
import sys
from array import array

import torch
from quanser.hardware import HIL

from quanser_env import QuanserEnv

DDPG_EXAMPLE_DIR = r"C:\Users\dnflt\git\link_rl\_01_code\_14_DDPG_TD3\_01_ddpg"
if DDPG_EXAMPLE_DIR not in sys.path:
    sys.path.insert(0, DDPG_EXAMPLE_DIR)

# noinspection PyUnresolvedReferences
from a_actor_and_q_critic import MODEL_DIR, Actor


def test(env: QuanserEnv, actor: Actor, num_episodes: int) -> None:
    for i in range(num_episodes):
        episode_reward = 0

        observation = env.reset()

        episode_steps = 0

        done = False

        while not done:
            episode_steps += 1
            action = actor.get_action(observation, exploration=False)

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

        actor = Actor(n_features=env.observation_space.shape[0], n_actions=env.action_space.shape[0])
        model_params = torch.load(os.path.join(MODEL_DIR, "ddpg_{0}_latest.pth".format(env_name)), weights_only=True)
        actor.load_state_dict(model_params)
        actor.eval()

        test(env, actor, num_episodes=num_episodes)
    finally:
        try:
            card.write_pwm(array('I', [0]), 1, array('d', [0.0]))
            card.write_digital(array('I', [0]), 1, array('I', [0]))
        finally:
            card.close()


if __name__ == "__main__":
    NUM_EPISODES = 3

    main_play(num_episodes=NUM_EPISODES)
