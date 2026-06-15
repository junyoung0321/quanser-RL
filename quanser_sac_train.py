import os
import sys
import time
from array import array
from datetime import datetime
from pathlib import Path
from shutil import copyfile

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from quanser.hardware import HIL

import wandb
from quanser_env import QuanserEnv

LINK_RL_ROOT = Path(__file__).resolve().parents[2]
if str(LINK_RL_ROOT) not in sys.path:
    sys.path.insert(0, str(LINK_RL_ROOT))

from _01_code._15_SAC._01_sac.a_sac_models import (
    DEVICE,
    MODEL_DIR,
    GaussianPolicy,
    ReplayBuffer,
    SoftQNetwork,
    Transition,
)


class SAC:
    def __init__(self, env: gym.Env, test_env: gym.Env, config: dict, use_wandb: bool):
        self.env = env
        self.test_env = test_env
        self.use_wandb = use_wandb

        self.env_name = config["env_name"]

        self.current_time = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S")

        if use_wandb:
            self.wandb = wandb.init(project="sac_{0}".format(self.env_name), name=self.current_time, config=config)
        else:
            self.wandb = None

        self.max_num_episodes = config["max_num_episodes"]
        self.batch_size = config["batch_size"]
        self.learning_rate = config["learning_rate"]
        self.gamma = config["gamma"]
        self.print_episode_interval = config["print_episode_interval"]
        self.validation_time_steps_interval = config["validation_time_steps_interval"]
        self.validation_num_episodes = config["validation_num_episodes"]
        self.episode_reward_avg_solved = config["episode_reward_avg_solved"]
        self.steps_between_train = config["steps_between_train"]
        self.soft_update_tau = config["soft_update_tau"]
        self.replay_buffer_size = config["replay_buffer_size"]
        self.learning_starts = config["learning_starts"]
        self.automatic_entropy_tuning = config["automatic_entropy_tuning"]

        n_features = env.observation_space.shape[0]
        n_actions = env.action_space.shape[0]

        self.policy = GaussianPolicy(n_features=n_features, n_actions=n_actions, action_space=env.action_space)
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=self.learning_rate)

        self.q_network = SoftQNetwork(n_features=n_features, n_actions=n_actions)
        self.target_q_network = SoftQNetwork(n_features=n_features, n_actions=n_actions)

        self.target_q_network.load_state_dict(self.q_network.state_dict())

        self.q_network_optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)

        self.replay_buffer = ReplayBuffer(capacity=self.replay_buffer_size)

        if self.automatic_entropy_tuning:
            self.target_entropy = -torch.prod(torch.Tensor(env.action_space.shape).to(DEVICE)).item()
            print("TARGET ENTROPY: {0}".format(self.target_entropy))
            self.log_alpha = torch.tensor(0.0, requires_grad=True, device=DEVICE)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=self.learning_rate)
            self.alpha = self.log_alpha.exp().item()
        else:
            self.alpha = 0.2

        self.time_steps = 0
        self.training_time_steps = 0

        self.max_alpha = 5.0

        self.total_train_start_time = None

    def reset_env(self, env: gym.Env):
        reset_result = env.reset()
        if isinstance(reset_result, tuple):
            return reset_result[0]
        return reset_result

    def train_loop(self) -> None:
        self.total_train_start_time = time.time()

        validation_episode_reward_avg = -1500
        policy_loss = q_1_td_loss = q_2_td_loss = alpha_loss = mu = entropy = 0.0
        episode_steps = 0
        reward_per_step = 0.0
        termination_reason = "not_started"

        is_terminated = False

        for n_episode in range(1, self.max_num_episodes + 1):
            episode_reward = 0
            episode_steps = 0
            termination_reason = "running"

            observation = self.reset_env(self.env)

            done = False

            while not done:
                self.time_steps += 1
                episode_steps += 1

                if self.time_steps < self.learning_starts:
                    action = self.env.action_space.sample()
                else:
                    action = self.policy.get_action(observation)

                next_observation, reward, terminated, truncated, info = self.env.step(action)

                episode_reward += reward

                applied_action = info.get("applied_action", action)
                transition = Transition(observation, applied_action, next_observation, reward, terminated)

                self.replay_buffer.append(transition)

                observation = next_observation
                done = terminated or truncated
                termination_reason = info.get("termination_reason", "running")

                if self.time_steps % self.steps_between_train == 0 and self.time_steps > self.learning_starts:
                    policy_loss, q_1_td_loss, q_2_td_loss, alpha_loss, mu, entropy = self.train()

                if self.time_steps % self.validation_time_steps_interval == 0:
                    validation_episode_reward_lst, validation_episode_reward_avg = self.validate()

                    if validation_episode_reward_avg > self.episode_reward_avg_solved:
                        print("Solved in {0:,} time steps ({1:,} training steps)!".format(self.time_steps, self.training_time_steps))
                        self.model_save(validation_episode_reward_avg)
                        is_terminated = True

            if n_episode % self.print_episode_interval == 0:
                print(
                    "[Epi. {:3,}, Time Steps {:6,}]".format(n_episode, self.time_steps),
                    "Epi. Reward: {:>9.3f},".format(episode_reward),
                    "Policy L.: {:>7.3f},".format(policy_loss),
                    "Critic L.: {:>7.3f}, {:>7.3f}".format(q_1_td_loss, q_2_td_loss),
                    "Alpha L.: {:>7.3f},".format(alpha_loss),
                    "Alpha: {:>7.3f},".format(self.alpha),
                    "Entropy: {:>7.3f},".format(entropy),
                    "Train Steps: {:5,}".format(self.training_time_steps),
                )

            if self.use_wandb:
                self.log_wandb(
                    validation_episode_reward_avg,
                    episode_reward,
                    policy_loss,
                    q_1_td_loss, q_2_td_loss,
                    alpha_loss,
                    mu,
                    entropy,
                    n_episode,
                    episode_steps,
                    episode_reward / max(episode_steps, 1),
                    termination_reason,
                )

            if is_terminated:
                if self.wandb:
                    for _ in range(5):
                        self.log_wandb(
                            validation_episode_reward_avg,
                            episode_reward,
                            policy_loss,
                            q_1_td_loss, q_2_td_loss,
                            alpha_loss,
                            mu,
                            entropy,
                            n_episode,
                            episode_steps,
                            episode_reward / max(episode_steps, 1),
                            termination_reason,
                        )
                break

        total_training_time = time.time() - self.total_train_start_time
        total_training_time = time.strftime("%H:%M:%S", time.gmtime(total_training_time))
        print("Total Training End : {}".format(total_training_time))
        if self.use_wandb:
            self.wandb.finish()

    def log_wandb(
        self,
        validation_episode_reward_avg: float,
        episode_reward: float,
        policy_loss: float,
        q_1_td_loss: float, q_2_td_loss: float,
        alpha_loss: float,
        mu: float,
        entropy: float,
        n_episode: float,
        episode_steps: int,
        reward_per_step: float,
        termination_reason: str,
    ) -> None:
        reward_per_step = episode_reward / max(episode_steps, 1)
        self.wandb.log(
            {
                "[VALIDATION] Mean Episode Reward ({0} Episodes)".format(
                    self.validation_num_episodes
                ): validation_episode_reward_avg,
                "[TRAIN] episode reward": episode_reward,
                "[TRAIN] policy loss": policy_loss,
                "[TRAIN] critic 1 loss": q_1_td_loss,
                "[TRAIN] critic 2 loss": q_2_td_loss,
                "[TRAIN] alpha loss": alpha_loss,
                "[TRAIN] alpha": self.alpha,
                "[TRAIN] mu": mu,
                "[TRAIN] entropy": entropy,
                "[TRAIN] episode steps": episode_steps,
                "[TRAIN] reward per step": reward_per_step,
                "[TRAIN] termination reason": termination_reason,
                "[TRAIN] Replay buffer": self.replay_buffer.size(),
                "training episode": n_episode,
                "training steps": self.training_time_steps,
            }
        )

    def train(self):
        self.training_time_steps += 1

        observations, actions, next_observations, rewards, dones = self.replay_buffer.sample(self.batch_size)

        with torch.no_grad():
            next_state_action, next_state_log_pi, _, _ = self.policy.sample(next_observations)
            qf1_next_target, qf2_next_target = self.target_q_network(next_observations, next_state_action)
            min_qf_next_target = torch.min(qf1_next_target, qf2_next_target) - self.alpha * next_state_log_pi
            min_qf_next_target[dones] = 0.0
            target_values = rewards + self.gamma * min_qf_next_target

        qf1, qf2 = self.q_network(observations, actions)
        qf1_loss = F.mse_loss(qf1, target_values)
        qf2_loss = F.mse_loss(qf2, target_values)
        qf_loss = qf1_loss + qf2_loss

        self.q_network_optimizer.zero_grad()
        qf_loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), 3.0)
        self.q_network_optimizer.step()

        sample_actions, log_pi, mu, entropy = self.policy.sample(observations, reparameterization_trick=True)

        qf1_pi, qf2_pi = self.q_network(observations, sample_actions)
        min_qf_pi = torch.min(qf1_pi, qf2_pi)

        policy_loss = -1.0 * (min_qf_pi - self.alpha * log_pi).mean()
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 3.0)
        self.policy_optimizer.step()

        if self.automatic_entropy_tuning:
            with torch.no_grad():
                _, log_pi, _, _ = self.policy.sample(observations)

            alpha_loss = (-self.log_alpha.exp() * (log_pi + self.target_entropy).detach()).mean()

            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            nn.utils.clip_grad_norm_([self.log_alpha], 3.0)
            self.alpha_optimizer.step()

            with torch.no_grad():
                self.alpha = self.log_alpha.exp().item()

                if self.alpha > self.max_alpha:
                    self.log_alpha.data = torch.log(torch.tensor(self.max_alpha))
        else:
            alpha_loss = torch.tensor(0.).to(DEVICE)

        self.soft_synchronize_models(
            source_model=self.q_network, target_model=self.target_q_network, tau=self.soft_update_tau
        )

        return policy_loss.item(), qf1_loss.item(), qf2_loss.item(), alpha_loss.item(), mu.mean().item(), entropy.item()

    def soft_synchronize_models(self, source_model, target_model, tau):
        source_model_state = source_model.state_dict()
        target_model_state = target_model.state_dict()
        for k, v in source_model_state.items():
            target_model_state[k] = tau * target_model_state[k] + (1.0 - tau) * v
        target_model.load_state_dict(target_model_state)

    def model_save(self, validation_episode_reward_avg: float) -> None:
        filename = "sac_{0}_{1:4.1f}_{2}.pth".format(self.env_name, validation_episode_reward_avg, self.current_time)
        torch.save(self.policy.state_dict(), os.path.join(MODEL_DIR, filename))

        copyfile(src=os.path.join(MODEL_DIR, filename), dst=os.path.join(MODEL_DIR, "sac_{0}_latest.pth".format(self.env_name)))

    def validate(self) -> tuple[np.ndarray, float]:
        episode_reward_lst = np.zeros(shape=(self.validation_num_episodes,), dtype=float)

        for i in range(self.validation_num_episodes):
            episode_reward = 0

            observation = self.reset_env(self.test_env)

            done = False

            while not done:
                action = self.policy.get_action(observation, exploration=False)

                next_observation, reward, terminated, truncated, _ = self.test_env.step(action)

                episode_reward += reward
                observation = next_observation
                done = terminated or truncated

            episode_reward_lst[i] = episode_reward

        episode_reward_avg = np.average(episode_reward_lst)

        total_training_time = time.time() - self.total_train_start_time
        total_training_time = time.strftime("%H:%M:%S", time.gmtime(total_training_time))

        print(
            "[Validation Episode Reward: {0}] Average: {1:.3f}, Elapsed Time: {2}".format(
                episode_reward_lst, episode_reward_avg, total_training_time
            )
        )
        return episode_reward_lst, episode_reward_avg


def main() -> None:
    print("TORCH VERSION:", torch.__version__)
    env_name = "QuanserQubeServo3-v0"

    print("Opening Quanser HIL card...", flush=True)
    card = HIL("qube_servo3_usb", "0")
    print("Quanser HIL card opened.", flush=True)
    try:
        print("Initializing QuanserEnv...", flush=True)
        env = QuanserEnv(card)
        print("QuanserEnv initialized.", flush=True)

        config = {
            "env_name": env_name,
            "max_num_episodes": 200_000,
            "batch_size": 256,
            "steps_between_train": 16,
            "replay_buffer_size": 1_000_000,
            "learning_rate": 0.00005,
            "gamma": 0.99,
            "soft_update_tau": 0.995,
            "print_episode_interval": 20,
            "validation_time_steps_interval": 20_000,
            "validation_num_episodes": 1,
            "episode_reward_avg_solved": 3500,
            "learning_starts": 5_000,
            "automatic_entropy_tuning": False,
        }

        use_wandb = True
        sac = SAC(env=env, test_env=env, config=config, use_wandb=use_wandb)
        sac.train_loop()
    finally:
        try:
            card.write_pwm(array('I', [0]), 1, array('d', [0.0]))
            card.write_digital(array('I', [0]), 1, array('I', [0]))
        finally:
            card.close()


if __name__ == "__main__":
    main()
