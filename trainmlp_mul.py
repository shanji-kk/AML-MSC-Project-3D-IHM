import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import matplotlib.pyplot as plt
import os
from gymnasium.envs.registration import register

register(
    id='Model_O_env-v1',
    entry_point="MO:modelO",
)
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
    def __init__(self, obs_dim, act_dim, gamma=0.95, lr=3e-6, clip=0.2):   
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.net = ActorCriticMLP(obs_dim, act_dim).to(self.device)
        self.optim = optim.Adam(self.net.parameters(), lr=lr)
        self.gamma = gamma
        self.clip = clip

    def select_action(self, obs):  # obs: [num_envs, obs_dim]
        obs = torch.tensor(obs, dtype=torch.float32).to(self.device)
        mu, std, v = self.net(obs)
        dist = Normal(mu, std)
        act = dist.sample()
        logp = dist.log_prob(act).sum(-1)
        return act.cpu().numpy(), logp.detach().cpu().numpy(), v.detach().cpu().numpy()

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
            loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy
            self.optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=10)
            self.optim.step()

if __name__ == '__main__':
    ENV_ID = 'Model_O_env-v1'
    MAX_EP = 4000
    STEPS = 2048
    NUM_ENVS = 8

    env = gym.make_vec(ENV_ID, num_envs=NUM_ENVS, vectorization_mode="async", render_mode='rgb_array')
    obs_dim = env.single_observation_space.shape[0]
    act_dim = env.single_action_space.shape[0]
    agent = PPO(obs_dim, act_dim)
    SAVE_DIR = "./results"
    os.makedirs(SAVE_DIR, exist_ok=True)
    best_return = -np.inf
    best_params_path = os.path.join(SAVE_DIR, "mlp_ppo_best_actor_critic_mul.pt")
    all_returns = []
    episode_count = 0
    ep_returns = np.zeros(NUM_ENVS)

    while episode_count < MAX_EP:
        obs = env.reset()[0]   # shape: (num_envs, obs_dim)
        batch_obs, batch_acts, batch_logps, batch_rews, batch_vals, batch_masks = [], [], [], [], [], []
        for step in range(STEPS):
            act, logp, val = agent.select_action(obs)
            next_obs, reward, done, trunc, info = env.step(act)
            batch_obs.append(obs)
            batch_acts.append(act)
            batch_logps.append(logp)
            batch_rews.append(reward)
            batch_vals.append(val)
            batch_masks.append(1.0 - (done | trunc))
            ep_returns += reward
            obs = next_obs

            for i in range(NUM_ENVS):
                if done[i] or trunc[i]:
                    all_returns.append(ep_returns[i])
                    if ep_returns[i] > best_return:
                        best_return = ep_returns[i]
                        torch.save(agent.net.state_dict(), best_params_path)
                        print(f"New best model saved at episode {episode_count+1} with return {best_return:.2f}")
                    ep_returns[i] = 0
                    episode_count += 1

            if episode_count >= MAX_EP:
                break


        batch_obs = np.concatenate(batch_obs, axis=0)
        batch_acts = np.concatenate(batch_acts, axis=0)
        batch_logps = np.concatenate(batch_logps, axis=0)
        batch_rews = np.concatenate(batch_rews, axis=0)
        batch_vals = np.concatenate(batch_vals, axis=0)
        batch_masks = np.concatenate(batch_masks, axis=0)

        batch_vals = np.append(batch_vals, 0)  
        advs = agent.compute_gae(batch_rews, batch_vals, batch_masks)
        advs = (advs - np.mean(advs)) / (np.std(advs) + 1e-8)
        rets = advs + batch_vals[:-1]
        agent.update(batch_obs, batch_acts, batch_logps, rets, advs)
    
        print(f"[Update Done] Episodes trained: {episode_count}, "
              f"Mean return (recent): {np.mean(all_returns[-NUM_ENVS*5:]):.2f}, "
              f"Best return so far: {best_return:.2f}")

    print("Loading best model for final evaluation/plotting.")
    agent.net.load_state_dict(torch.load(best_params_path))
    np.save(os.path.join(SAVE_DIR, "mlp_ppo_returns.npy"), np.array(all_returns))
    plt.plot(all_returns)
    plt.xlabel('Episode')
    plt.ylabel('Return')
    plt.title('PPO Training Curve (Parallel Envs)')
    plt.show()
