from stable_baselines3 import PPO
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
register(id='Model_O_env-v1', entry_point="MO:modelO")
SAVE_DIR = "./results"

def make_env():
    env = gym.make('Model_O_env-v1', render_mode="rgb_array")
    monitor_path = os.path.join(SAVE_DIR, "monitor.csv")
    env = Monitor(env, filename=monitor_path, info_keywords=("terminated","truncated","level"))

    return env

vec_env = DummyVecEnv([make_env])
vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True)

MAX_EP = 1000
STEPS = 1024
# 定义网络结构
policy_kwargs = dict(net_arch=[dict(pi=[512, 512], vf=[512, 512])])
model = PPO("MlpPolicy", vec_env,
            clip_range=0.1, policy_kwargs=policy_kwargs, verbose=1, tensorboard_log="./tb_logs/", device="cpu")
model.learn(total_timesteps=MAX_EP * STEPS)
vec_env.save("vecnormalize_stats.pkl")
model.save("ppo_model_o")
vec_env.close()


monitor_path = os.path.join(SAVE_DIR, "monitor.csv")
# 2. 读取数据
#    monitor.csv 第一行是注释，需要跳过
df = pd.read_csv(monitor_path, skiprows=1)
# df.columns 包含 ['r', 'l', 't'], 其中：
#   r: 该 episode 的总回报
#   l: 该 episode 的长度（步数）
#   t: 累计训练时间（秒）

# 3. 绘制原始曲线 + 滑动平均曲线
window = 20
df['r_smooth'] = df['r'].rolling(window=window, min_periods=1, center=True).mean()

plt.figure(figsize=(8,5))
plt.plot(df.index, df['r'], alpha=0.3, label='Raw Return')
plt.plot(df.index, df['r_smooth'], label=f'Smoothed (w={window})')
plt.xlabel('Episode')
plt.ylabel('Return')
plt.title('PPO Training Curve')
plt.legend()

# 4. 保存图像到 results 目录
SAVE_DIR = "./results"
os.makedirs(SAVE_DIR, exist_ok=True)
save_path = os.path.join(SAVE_DIR, "ppo_training_curve.png")
plt.savefig(save_path)
print(f"📈 Training curve saved to {save_path}")

# 可选：展示图像
plt.show()