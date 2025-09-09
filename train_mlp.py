import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import matplotlib.pyplot as plt
from gymnasium.envs.registration import register
import mujoco
import os
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

SAVE_DIR = "./results"
class ActorCriticMLP(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        hidden_dims = [512, 512]
        layers = []
        last_dim = obs_dim
        for h in hidden_dims:
            layers.append(nn.Linear(last_dim, h))
            layers.append(nn.ReLU())
            last_dim = h
        self.shared = nn.Sequential(*layers)
        self.mu = nn.Linear(last_dim, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))
        self.v = nn.Linear(last_dim, 1)

    def forward(self, x):
        z = self.shared(x)
        mu = self.mu(z)
        std = torch.clamp(self.log_std, -20, 2).exp()
        v = self.v(z)
        return mu, std, v

class PPO:
    def __init__(self, obs_dim, act_dim, gamma=0.95, lr=1e-5, clip=0.1):   
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.net = ActorCriticMLP(obs_dim, act_dim).to(self.device)
        self.optim = optim.Adam(self.net.parameters(), lr=lr)
        self.gamma = gamma
        self.clip = clip

    def select_action(self, obs):
        obs = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(self.device)
        mu, std, v = self.net(obs)
        dist = Normal(mu, std)
        act = mu.squeeze(0).cpu().detach().numpy()
        act = dist.sample()
        logp = dist.log_prob(act).sum(-1)
        return act.squeeze(0).cpu().numpy(), logp.item(), v.item()

    def compute_gae(self, rewards, values, masks, gamma=0.99, lam=0.95):
        adv = np.zeros_like(rewards)
        last_gae = 0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * values[t + 1] * masks[t] - values[t]
            adv[t] = last_gae = delta + gamma * lam * masks[t] * last_gae
        return adv

    def update(self, obs_seq, acts_seq, logps_old_seq, rets_seq, advs_seq, epochs=10):
        obs = torch.tensor(np.array(obs_seq), dtype=torch.float32).to(self.device)
        acts = torch.tensor(np.array(acts_seq), dtype=torch.float32).to(self.device)
        logps_old = torch.tensor(np.array(logps_old_seq), dtype=torch.float32).to(self.device)
        rets = torch.tensor(np.array(rets_seq), dtype=torch.float32).to(self.device)
        advs = torch.tensor(np.array(advs_seq), dtype=torch.float32).to(self.device)
        for _ in range(epochs):
            mu, std, val = self.net(obs)
            dist = Normal(mu, std)
            logp = dist.log_prob(acts).sum(-1)
            ratio = torch.exp(logp - logps_old)
            surr1 = ratio * advs
            surr2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * advs
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = ((val.squeeze(-1) - rets) ** 2).mean()
            entropy = dist.entropy().mean()
            loss = actor_loss + 0.5 * critic_loss - 0.1 * entropy
            self.optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=10)
            self.optim.step()

def make_env():
    return gym.make('Model_O_env-v1', render_mode=None)


register(
    id='Model_O_env-v1',
    entry_point="MO:modelO",
)

if __name__ == '__main__':
    ENV_ID = 'Model_O_env-v1'
    MAX_EP = 4000
    STEPS = 1024
    BATCH_EPISODES = 16
    env = gym.make(ENV_ID, render_mode="None")
    # 将环境包装成向量化环境并使用 VecNormalize
    vec_env = DummyVecEnv([make_env])
    # norm_obs=True 标准化观测；norm_reward=True 标准化回报
    env = VecNormalize(vec_env, norm_obs=True, norm_reward=True)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    agent = PPO(obs_dim, act_dim)

    os.makedirs(SAVE_DIR, exist_ok=True)
    best_return = -np.inf
    best_params_path = os.path.join(SAVE_DIR, "mlp_ppo_best_actor_critic_4.pt")
    all_returns = []
    episode_count = 0

    while episode_count < MAX_EP:
        batch_obs, batch_acts, batch_logps, batch_rews, batch_vals, batch_masks = [], [], [], [], [], []
        batch_return = []
        for _ in range(BATCH_EPISODES):
            obs = env.reset()[0]
            ep_obs, ep_acts, ep_logps, ep_rews, ep_vals, ep_masks = [], [], [], [], [], []
            ep_return = 0
            for step in range(STEPS):
                act, logp, val = agent.select_action(obs)
                
                next_obs, reward, done, trunc, info = env.step(act)
                ep_obs.append(obs)
                ep_acts.append(act)
                ep_logps.append(logp)
                ep_rews.append(reward)
                ep_vals.append(val)
                ep_masks.append(1.0 - float(done or trunc))
                ep_return += reward
                obs = next_obs
                if done or trunc:
                    all_returns.append(ep_return)
                    batch_return.append(ep_return)
                    if ep_return > best_return:
                        best_return = ep_return
                        torch.save(agent.net.state_dict(), best_params_path)
                        print(f"New best model saved at episode {episode_count+1} with return {best_return:.2f}")
                    break
            batch_obs += ep_obs
            batch_acts += ep_acts
            batch_logps += ep_logps
            batch_rews += ep_rews
            batch_vals += ep_vals
            batch_masks += ep_masks
            episode_count += 1

        with torch.no_grad():
            last_val = agent.net(torch.tensor(env.reset()[0], dtype=torch.float32).unsqueeze(0).to(agent.device))[2].item()
        batch_vals.append(last_val)
        advs = agent.compute_gae(np.array(batch_rews), batch_vals, batch_masks)
        advs = (advs - np.mean(advs)) / (np.std(advs) + 1e-8)
        rets = np.array(advs) + np.array(batch_vals[:-1])
        agent.update(batch_obs, batch_acts, batch_logps, rets, advs)


        print(f"[Update Done] Episodes trained: {episode_count}, "
              f"Recent batch mean return: {np.mean(batch_return):.2f}, "
              f"Best return so far: {best_return:.2f}")
    last_params_path = os.path.join(SAVE_DIR, "mlp_ppo_last_actor_critic.pt")
    torch.save(agent.net.state_dict(), last_params_path)
    vec_env.save("vecnormalize_stats.pkl")
    print(f"Last model saved to {last_params_path}")
    print("Loading best model for final evaluation/plotting.")
    agent.net.load_state_dict(torch.load(best_params_path))
    np.save(os.path.join(SAVE_DIR, "mlp_ppo_returns.npy"), np.array(all_returns))

    plt.plot(all_returns)
    plt.xlabel('Episode')
    plt.ylabel('Return')
    plt.title('PPO Training Curve (best checkpoint used for final eval)')
    plt.show() 