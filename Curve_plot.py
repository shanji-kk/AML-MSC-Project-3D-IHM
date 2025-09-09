import pandas as pd
import matplotlib.pyplot as plt
import glob

csv_files = glob.glob("results/pickup/*.csv")

window = 20  

plt.figure(figsize=(8, 6))

for file in csv_files:
    df = pd.read_csv(file, comment='#')
    df["total_l"] = df["l"].cumsum()
    df["r_smooth"] = df["r"].rolling(window=window, min_periods=1, center=True).mean()
    plt.plot(df["total_l"], df["r_smooth"], label=file.split("\\")[-1])

plt.xlabel("Total timesteps", fontsize=20)
plt.ylabel("Reward (smoothed)", fontsize=20)
plt.title(f"[PICKUP] Reward vs Total timesteps", fontsize=20)
plt.legend(fontsize=16)
plt.grid(True)
plt.show()





# window = 20  # 平滑窗口

# plt.figure(figsize=(8, 6))

# for file in csv_files:
#     df = pd.read_csv(file, comment='#')

#     # 全局 timestep
#     df["total_l"] = df["l"].cumsum()

#     # 成功 = terminated=True → 1，否则 0
#     df["success"] = df["terminated"].astype(int)

#     # 滑动平均计算 success rate
#     df["success_rate"] = df["success"].rolling(window=window, min_periods=1, center=True).mean()

#     # 画曲线
#     plt.plot(df["total_l"], df["success_rate"], label=file.split("\\")[-1])

# plt.xlabel("Total timesteps", fontsize=20)
# plt.ylabel("Success Rate (smoothed)", fontsize=20)
# plt.title(f"[PICKUP] Success Rate vs Total timesteps",fontsize=20)
# plt.legend(fontsize=16)
# plt.grid(True)
# plt.show()