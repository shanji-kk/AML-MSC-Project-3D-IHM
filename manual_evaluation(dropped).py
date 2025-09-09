import gymnasium as gym
from gymnasium.wrappers import RecordEpisodeStatistics, RecordVideo
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import os

# 环境注册
from gymnasium.envs.registration import register
register(
    id='Model_O_env-v1',
    entry_point="MO:modelO",
)

# 打印 wrapper：确保实际 step 的 action 输出到控制台
class LoggingEnv(gym.Wrapper):
    def step(self, action):
        print("→ action to env:", action)
        return super().step(action)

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
    def __init__(self, obs_dim, act_dim, gamma=0.95, lr=3e-6, clip=0.1):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.net = ActorCriticMLP(obs_dim, act_dim).to(self.device)
        self.optim = optim.Adam(self.net.parameters(), lr=lr)
        self.gamma = gamma
        self.clip = clip

    def select_action(self, obs):
        obs = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(self.device)
        mu, std, v = self.net(obs)
        dist = Normal(mu, std)
        act = dist.sample()
        logp = dist.log_prob(act).sum(-1)
        return act.squeeze(0).cpu().numpy(), logp.item(), v.item()

    # ...（compute_gae, update 同训练文件）...

def evaluate(agent, env, n_episodes=5, STEPS=512):
    returns = []
    lengths = []
    for ep in range(n_episodes):
        obs, _ = env.reset()
        ep_return = 0
        for step in range(STEPS):
            # —— 这里改成和训练里一模一样的 select_action —— 
            act, logp, val = agent.select_action(obs)
            next_obs, reward, done, trunc, info = env.step(act)

            ep_return += reward
            obs = next_obs
            if done or trunc:
                returns.append(ep_return)
                lengths.append(step + 1)
                break

    print(f"\nEval over {n_episodes} episodes: "
          f"mean_return = {np.mean(returns):.2f}, std = {np.std(returns):.2f}")
    return returns, lengths

if __name__ == '__main__':
    ENV_ID = 'Model_O_env-v1'
    video_dir = "./results/videos"
    os.makedirs(video_dir, exist_ok=True)

    # 构造环境
    base_env = gym.make(ENV_ID, render_mode="rgb_array")
    base_env = RecordEpisodeStatistics(base_env)
    wrapped = RecordVideo(
        base_env,
        video_folder=video_dir,
        episode_trigger=lambda ep: True
    )
    eval_env = LoggingEnv(wrapped)

    obs_dim = eval_env.observation_space.shape[0]
    act_dim = eval_env.action_space.shape[0]
    agent = PPO(obs_dim, act_dim)

    # 加载最优模型
    SAVE_DIR = "./results"
    best_params_path = os.path.join(SAVE_DIR, "mlp_ppo_best_actor_critic_test.pt")
    state_dict = torch.load(best_params_path, map_location=agent.device)
    agent.net.load_state_dict(state_dict)
    agent.net.eval()

    print("Starting evaluation...")
    returns, lengths = evaluate(agent, eval_env, n_episodes=1)


    eval_env.close()
    print(f"Episode rewards: {returns}, lengths: {lengths}")
    print(f"Videos saved in {video_dir}")
