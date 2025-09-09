import numpy as np

theta = np.deg2rad(30)  # 角度转弧度
axis = np.array([0, 0, 1])  # Z 轴
axis = axis / np.linalg.norm(axis)

w = np.cos(theta / 2)
xyz = axis * np.sin(theta / 2)
quat = np.concatenate(([w], xyz))
print(quat)  # [0.7071, 0, 0, 0.7071]