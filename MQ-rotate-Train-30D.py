from stable_baselines3 import PPO, SAC, DDPG
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from gymnasium.envs.registration import register
import gymnasium as gym
import matplotlib.pyplot as plt
import os
import torch
import torch.nn as nn
import torch.optim as optim
from stable_baselines3.common.monitor import Monitor
import pandas as pd
register(id='Model_Q_env_ROTATE_30D', entry_point="MQ-rotate-30D:modelQ_rotate_30D")
SAVE_DIR = "./results"

def make_env():
    env = gym.make('Model_Q_env_ROTATE_30D', render_mode="rgb_array")
    monitor_path = os.path.join(SAVE_DIR, "PPO_Q_rotate_30D.csv")
    env = Monitor(env, filename=monitor_path, info_keywords=("terminated","truncated","level"))
    return env

vec_env = DummyVecEnv([make_env])
vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True)
MAX_EP = 500
STEPS =  2048
policy_kwargs = dict(net_arch=[dict(pi=[512, 512, 256], vf=[512, 512])])
model = PPO("MlpPolicy", vec_env,
            clip_range=0.1, policy_kwargs=policy_kwargs, verbose=1, 
            tensorboard_log="./tb_logs/", device="cuda")
# model = SAC("MlpPolicy", vec_env,
#             learning_rate=3e-4, batch_size=256,
#             buffer_size=1_000_000, ent_coef="auto",
#             tensorboard_log="./tb_logs/", verbose=1)
# policy_kwargs = dict(net_arch=[400, 300])  # 推荐结构（DDPG论文里用的）
# model = DDPG(
#     "MlpPolicy", vec_env, learning_rate=1e-3,  buffer_size=1000000, 
#     learning_starts=10000, batch_size=256, tau=0.005, gamma=0.99, 
#     policy_kwargs=policy_kwargs, verbose=1,tensorboard_log="./tb_logs/", 
#     device="cuda"
# )
model.learn(total_timesteps=MAX_EP * STEPS)
vec_env.save("PPO_vecnormalize_stats_model_Q_rotate_30D.pkl")
model.save("PPO_model_Q_worked_rotate_30D")
vec_env.close()
monitor_path = os.path.join(SAVE_DIR, "PPO_Q_rotate_30D.csv.monitor.csv")
df = pd.read_csv(monitor_path, skiprows=1)
window = 20
df['r_smooth'] = df['r'].rolling(window=window, min_periods=1, center=True).mean()

plt.figure(figsize=(8,5))
plt.plot(df.index, df['r'], alpha=0.3, label='Raw Return')
plt.plot(df.index, df['r_smooth'], label=f'Smoothed (w={window})')
plt.xlabel('Episode')
plt.ylabel('Return')
plt.title('SAC Training Curve')
plt.legend()

SAVE_DIR = "./results"
os.makedirs(SAVE_DIR, exist_ok=True)
save_path = os.path.join(SAVE_DIR, "sac_training_slide_curve_MODEL_Q.png")
plt.savefig(save_path)
print(f"Training curve saved to {save_path}")
plt.show()