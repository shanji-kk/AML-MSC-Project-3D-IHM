import numpy as np
import mujoco
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
import os


class modelO_rotate_15D(MujocoEnv, utils.EzPickle):
    metadata = {
        "render_modes": [
            "human",
            "rgb_array",
            "depth_array",
            
        ],
        "render_fps": 250,
    }

    def __init__(self, render_mode=None, **kwargs):
            print("[modelO] loaded from", __file__, flush=True)
            utils.EzPickle.__init__(self, **kwargs)
            observation_space = Box(low=-np.inf, high=np.inf, shape=(52,), dtype=np.float64)
            model_path = os.path.abspath("Gripper/DPALI-rotate.xml")
            self.stablecount = 0
            self.stable_reward_given = False
            self.level = 0
            super().__init__(model_path=model_path, frame_skip=2,
                            render_mode=render_mode,
                            observation_space=observation_space, **kwargs)
            ctrl_range = self.model.actuator_ctrlrange
            self.ctrl_low = ctrl_range[:, 0]
            self.ctrl_high = ctrl_range[:, 1]
            self.act_mid = (self.ctrl_high + self.ctrl_low) / 2.0
            self.act_range = (self.ctrl_high - self.ctrl_low) / 2.0
            self.action_space = Box(low=-1.0, high=1.0,
                                    shape=(self.model.nu,), dtype=np.float32)

    def step(self, a):
        self.render()
        terminated = False
        truncated = False
        reward = 0.0
        
        object_pos = self.get_body_com("object0")
        target_pos = self.get_body_com("target:show_ori")
        
        tip_to_obj_site = [np.linalg.norm(self.get_body_com("Hard_tip_L") - self.get_site_pos("object0:site_L")),
            np.linalg.norm(self.get_body_com("Hard_tip_R") - self.get_site_pos("object0:site_R")),]
        tip_to_obj = [np.linalg.norm(self.get_body_com("Hard_tip_L") - self.get_body_com("object0")),
            np.linalg.norm(self.get_body_com("Hard_tip_R") - self.get_body_com("object0")),
            np.linalg.norm(self.get_body_com("Hard_tip_U") - self.get_body_com("object0")),]

        reward += sum([max(0, 0.03 - d) * 0.1 for d in tip_to_obj])

        d_obj = np.linalg.norm(object_pos - target_pos)
        n_contact = 0
        tip_geoms = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "Hard_tip_L_0"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "Hard_tip_R_0"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "Hard_tip_U_0"),]
        object_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "object0")

        contact_force_info = []
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            geoms = [c.geom1, c.geom2]
            if object_geom in geoms and any(tip in geoms for tip in tip_geoms):
                n_contact += 1
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, i, force)
                contact_force_info.append({
                    'pair': (
                        mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1),
                        mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
                    ),
                })

        object_center = object_pos
        tip_L = self.get_body_com("Hard_tip_L")
        tip_R = self.get_body_com("Hard_tip_R")
        obj_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "object0")
        target_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target:show_ori")
        object_quat = self.data.xquat[obj_id]
        target_quat = self.data.xquat[target_id]

        # 计算四元数夹角：
        quat_dot = abs(np.dot(object_quat, target_quat))
        quat_dot = np.clip(quat_dot, -1.0, 1.0)
        ang_diff = 2 * np.arccos(quat_dot)
        w_ori = 0.1  
        r_ori = w_ori * (1.0 - ang_diff / np.pi)  

        # if ang_diff <= 0.5:
        #     reward += 0.2
        # if ang_diff <= 0.3:
        #     reward += 0.3
        # if ang_diff < 0.1:
        #     self.stablecount += 1
        #     reward += 0.5
        # if ang_diff < 0.05:
        #     self.stablecount += 1
        #     reward += 1
        #     self.level += 1
        # else:
        #     self.stablecount = 0
        if d_obj <= 0.01 and ang_diff <= 0.5 : 
            reward += 0.1
        if 0.006 <= d_obj < 0.01  and ang_diff <= 0.3:
            reward += 0.2
        if 0.002 <= d_obj < 0.006 and ang_diff <= 0.2:
            reward += 0.3
        if 0.002 <= d_obj < 0.003 and 0.08 <= ang_diff < 0.1:
            reward += 0.5
            self.level
        if d_obj < 0.002 and ang_diff < 0.08:
            self.stablecount += 1
            reward += 1
            self.level += 1
        else:
            self.stablecount = 0
            
        if (self.stablecount >= 100 and not self.stable_reward_given):
            reward += 1000
            self.stable_reward_given = True
            terminated = True
            print(f"stable")

        drop_z_threshold = 0.015
        if object_pos[2] < drop_z_threshold:
            reward += -100
            print("dropped")

        if self.current_step >= self.max_steps-1:
            truncated = True
        if object_pos[2] < drop_z_threshold:
            terminated = True
            
        a = np.clip(a, self.action_space.low, self.action_space.high)
        ctrl = self.act_mid + a * self.act_range
        ctrl = np.clip(ctrl, self.ctrl_low, self.ctrl_high)
        self.do_simulation(ctrl, self.frame_skip)
        ob = self._get_obs().astype(np.float32)
        

        self.current_step += 1
        info = dict(
            tip_to_obj=tip_to_obj,
            d_obj=d_obj,
            terminated=terminated,
            truncated=truncated,
            level=self.level,
            dropped=(object_pos[2] < drop_z_threshold)
        )
        return ob, reward, terminated, truncated, info

    def viewer_setup(self):
        assert self.viewer is not None
        self.viewer.cam.trackbodyid = -1
        self.viewer.cam.distance = 4.0

    

    def reset_model(self):
        self.current_step = 0
        self.max_steps = 2048
        qpos = self.init_qpos
        qvel = self.init_qvel
        self.set_state(qpos, qvel)
        self.stablecount = 0
        self.stable_reward_given = False
        self.level = 0
        return self._get_obs()
    def get_site_pos(self, name):
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
        return self.data.site_xpos[site_id]
    def _get_obs(self):
        return np.concatenate(
            [
                self.data.qpos.flat[:14],
                self.data.qvel.flat[:14],
                self.get_body_com("Hard_tip_L"),
                self.get_body_com("Hard_tip_R"),
                self.get_body_com("Hard_tip_U"),
                self.get_body_com("object0"),
                self.get_body_com("target:show_ori"),
                self.get_site_pos("object0:site_L"),
                self.get_site_pos("object0:site_R"),
                self.get_site_pos("object0:site_U"),
            ]
        )