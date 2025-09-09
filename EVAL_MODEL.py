import os
import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from gymnasium.envs.registration import register

register(id='Model_X_env_reposition', entry_point="MX-reposition:modelX_reposition")

SAVE_DIR = "./results"



def make_env(seed=None):
    def _init():
        env = gym.make('Model_X_env_reposition', render_mode="human")
        if seed is not None:
            env.reset(seed=seed)
        return env
    return _init

vec_env = DummyVecEnv([make_env(seed=np.random.randint(0, 100000))])
vec_env = VecNormalize.load("vecnormalize_stats_model_X_reposition.pkl", vec_env)

# def make_env():
#     env = gym.make('Model_X_env_reposition', render_mode="human")
#     return env
# vec_env = DummyVecEnv([make_env])
# vec_env = VecNormalize.load("vecnormalize_stats_model_X_reposition.pkl", vec_env)
vec_env.training = False
vec_env.norm_reward = False


model = SAC.load("SAC_model_X_worked_reposition.zip", env=vec_env)


obs = vec_env.reset()
for i in range(2048):  
    action, _states = model.predict(obs, deterministic=False)  
    obs, reward, done, info = vec_env.step(action)
    vec_env.render()
    if  done:
        print("Episode finished, resetting...")
        obs = vec_env.reset()