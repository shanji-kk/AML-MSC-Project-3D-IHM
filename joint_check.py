import mujoco

# 加载模型
model = mujoco.MjModel.from_xml_path("Gripper/DPALI-O-pickup.xml")

print("=== qpos 索引区间 与 joint 名称 ===")
for j in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
    start = model.jnt_qposadr[j]
    end = model.jnt_qposadr[j+1] if j+1 < model.njnt else model.nq
    length = end - start
    print(f"qpos[{start}:{end}]  ({length}-dim) ← joint '{name}'")

print("\n=== qvel 索引区间 与 joint 名称 ===")
for j in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
    start = model.jnt_dofadr[j]
    end = model.jnt_dofadr[j+1] if j+1 < model.njnt else model.nv
    length = end - start
    print(f"qvel[{start}:{end}]  ({length}-dim) ← joint '{name}'")
