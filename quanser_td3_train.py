import os
import time
from array import array
from datetime import datetime
from shutil import copyfile

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from quanser.hardware import HIL

import wandb
from quanser_env import QuanserEnv
from quanser_td3_models import DEVICE, MODEL_DIR, Actor, ReplayBuffer, Transition, TwinQCritic


class TD3:
    def __init__(self, env: gym.Env, test_env: gym.Env, config: dict, use_wandb: bool):
        self.env = env
        self.test_env = test_env
        self.use_wandb = use_wandb

        self.env_name = config["env_name"]
        self.current_time = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S")

        if use_wandb:
            self.wandb = wandb.init(project="TD3_{0}".format(self.env_name), name=self.current_time, config=config)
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
        self.learning_starts = config["learning_starts"]
        self.soft_update_tau = config["soft_update_tau"]
        self.replay_buffer_size = config["replay_buffer_size"]
        self.policy_update_delay = config["policy_update_delay"]
        self.target_policy_noise = config["target_policy_noise"]
        self.target_policy_noise_clip = config["target_policy_noise_clip"]
        self.exploration_noise_std = config["exploration_noise_std"]

        self.n_features = env.observation_space.shape[0]
        self.n_actions = env.action_space.shape[0]

        self.actor = Actor(
            n_features=self.n_features,
            n_actions=self.n_actions,
            exploration_noise_std=self.exploration_noise_std,
        )
        self.target_actor = Actor(n_features=self.n_features, n_actions=self.n_actions)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.learning_rate)

        self.twin_q_critic = TwinQCritic(n_features=self.n_features, n_actions=self.n_actions)
        self.target_twin_q_critic = TwinQCritic(n_features=self.n_features, n_actions=self.n_actions)
        self.target_twin_q_critic.load_state_dict(self.twin_q_critic.state_dict())
        self.twin_q_critic_optimizer = optim.Adam(self.twin_q_critic.parameters(), lr=self.learning_rate)

        self.replay_buffer = ReplayBuffer(capacity=self.replay_buffer_size)
        self.time_steps = 0
        self.training_time_steps = 0
        self.total_train_start_time = None

    def reset_env(self, env: gym.Env):
        reset_result = env.reset()
        if isinstance(reset_result, tuple):
            return reset_result[0]
        return reset_result

    def train_loop(self) -> None:
        self.total_train_start_time = time.time()
        validation_episode_reward_avg = -1500
        policy_loss = critic_loss = mu_v = 0.0
        is_terminated = False

        for n_episode in range(1, self.max_num_episodes + 1):
            episode_reward = 0.0
            observation = self.reset_env(self.env)
            self.actor.reset_noise()
            done = False

            while not done:
                self.time_steps += 1
                if self.time_steps <= self.learning_starts:
                    action = self.actor.get_warmup_action()
                else:
                    action = self.actor.get_action(observation)

                next_observation, reward, terminated, truncated, info = self.env.step(action)
                episode_reward += reward

                applied_action = info.get("applied_action", action)
                transition = Transition(observation, applied_action, next_observation, reward, terminated)
                self.replay_buffer.append(transition)

                observation = next_observation
                done = terminated or truncated

                if self.time_steps % self.steps_between_train == 0 and self.time_steps > self.learning_starts:
                    policy_loss, critic_loss, mu_v = self.train()

                if self.time_steps % self.validation_time_steps_interval == 0:
                    validation_episode_reward_lst, validation_episode_reward_avg = self.validate()

                    if validation_episode_reward_avg > self.episode_reward_avg_solved:
                        print("Solved in {0:,} time steps ({1:,} training steps)!".format(self.time_steps, self.training_time_steps))
                        self.model_save(validation_episode_reward_avg)
                        is_terminated = True

            if n_episode % self.print_episode_interval == 0:
                print(
                    "[Episode {:3,}, Time Steps {:6,}]".format(n_episode, self.time_steps),
                    "Episode Reward: {:>9.3f},".format(episode_reward),
                    "Policy Loss: {:>7.3f},".format(policy_loss),
                    "Critic Loss: {:>7.3f},".format(critic_loss),
                    "Training Steps: {:5,}, ".format(self.training_time_steps),
                )

            if self.use_wandb:
                self.log_wandb(validation_episode_reward_avg, episode_reward, policy_loss, critic_loss, mu_v, n_episode)

            if is_terminated:
                if self.wandb:
                    for _ in range(5):
                        self.log_wandb(validation_episode_reward_avg, episode_reward, policy_loss, critic_loss, mu_v, n_episode)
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
        critic_loss: float,
        mu_v: float,
        n_episode: float,
    ) -> None:
        self.wandb.log(
            {
                "[VALIDATION] Mean Episode Reward ({0} Episodes)".format(self.validation_num_episodes): validation_episode_reward_avg,
                "[TRAIN] Episode Reward": episode_reward,
                "[TRAIN] Policy Loss": policy_loss,
                "[TRAIN] Critic Loss": critic_loss,
                "[TRAIN] mu_v": mu_v,
                "[TRAIN] Replay buffer": self.replay_buffer.size(),
                "Training Episode": n_episode,
                "Training Steps": self.training_time_steps,
            }
        )

    def train(self) -> tuple[float, float, float]:
        self.training_time_steps += 1
        observations, actions, next_observations, rewards, dones = self.replay_buffer.sample(self.batch_size)

        with torch.no_grad():
            noise = torch.randn_like(actions) * self.target_policy_noise
            noise = noise.clamp(-self.target_policy_noise_clip, self.target_policy_noise_clip)

            next_mu_v = self.target_actor(next_observations)
            next_actions = (next_mu_v + noise).clamp(-1.0, 1.0)
            next_q1, next_q2 = self.target_twin_q_critic(next_observations, next_actions)
            next_q_values = torch.min(next_q1, next_q2).squeeze(dim=-1)
            next_q_values[dones] = 0.0
            target_values = rewards.squeeze(dim=-1) + self.gamma * next_q_values

        q1_values, q2_values = self.twin_q_critic(observations, actions)
        q1_values = q1_values.squeeze(dim=-1)
        q2_values = q2_values.squeeze(dim=-1)
        critic_loss = F.mse_loss(target_values, q1_values) + F.mse_loss(target_values, q2_values)

        self.twin_q_critic_optimizer.zero_grad()
        critic_loss.backward()
        self.twin_q_critic_optimizer.step()

        actor_loss = torch.tensor(0.0, device=DEVICE)
        mu_v = torch.tensor(0.0, device=DEVICE)

        if self.training_time_steps % self.policy_update_delay == 0:
            mu_v = self.actor(observations)
            q_v = self.twin_q_critic.q1_value(observations, mu_v)
            actor_loss = -1.0 * q_v.mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            self.soft_synchronize_models(source_model=self.actor, target_model=self.target_actor, tau=self.soft_update_tau)
            self.soft_synchronize_models(source_model=self.twin_q_critic, target_model=self.target_twin_q_critic, tau=self.soft_update_tau)

        return actor_loss.item(), critic_loss.item(), mu_v.mean().item()

    def soft_synchronize_models(self, source_model, target_model, tau):
        source_model_state = source_model.state_dict()
        target_model_state = target_model.state_dict()
        for k, v in source_model_state.items():
            target_model_state[k] = tau * target_model_state[k] + (1.0 - tau) * v
        target_model.load_state_dict(target_model_state)

    def model_save(self, validation_episode_reward_avg: float) -> None:
        filename = "td3_{0}_{1:4.1f}_{2}.pth".format(self.env_name, validation_episode_reward_avg, self.current_time)
        torch.save(self.actor.state_dict(), os.path.join(MODEL_DIR, filename))
        copyfile(src=os.path.join(MODEL_DIR, filename), dst=os.path.join(MODEL_DIR, "td3_{0}_latest.pth".format(self.env_name)))

    def validate(self) -> tuple[np.ndarray, float]:
        episode_reward_lst = np.zeros(shape=(self.validation_num_episodes,), dtype=float)

        for i in range(self.validation_num_episodes):
            episode_reward = 0.0
            observation = self.reset_env(self.test_env)
            done = False

            while not done:
                action = self.actor.get_action(observation, exploration=False)
                next_observation, reward, terminated, truncated, _ = self.test_env.step(action)
                episode_reward += reward
                observation = next_observation
                done = terminated or truncated

            episode_reward_lst[i] = episode_reward

        episode_reward_avg = np.average(episode_reward_lst)
        total_training_time = time.time() - self.total_train_start_time
        total_training_time = time.strftime("%H:%M:%S", time.gmtime(total_training_time))
        print("[Validation Episode Reward: {0}] Average: {1:.3f}, Elapsed Time: {2}".format(episode_reward_lst, episode_reward_avg, total_training_time))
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
            "learning_starts": 8_000,
            "replay_buffer_size": 1_000_000,
            "learning_rate": 0.00005,
            "gamma": 0.99,
            "soft_update_tau": 0.995,
            "exploration_noise_std": 0.5,
            "target_policy_noise": 0.1,
            "target_policy_noise_clip": 0.2,
            "policy_update_delay": 2,
            "print_episode_interval": 20,
            "validation_time_steps_interval": 10_000,
            "validation_num_episodes": 1,
            "episode_reward_avg_solved": 3500,
        }

        use_wandb = True
        td3 = TD3(env=env, test_env=env, config=config, use_wandb=use_wandb)
        td3.train_loop()
    finally:
        try:
            card.write_pwm(array('I', [0]), 1, array('d', [0.0]))
            card.write_digital(array('I', [0]), 1, array('I', [0]))
        finally:
            card.close()


if __name__ == "__main__":
    main()
