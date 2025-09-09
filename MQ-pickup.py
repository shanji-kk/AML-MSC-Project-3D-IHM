import numpy as np
import mujoco
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
import os


class modelQ_pickup(MujocoEnv, utils.EzPickle):
    metadata = {
        "render_modes": [
            "human",
            "rgb_array",
            "depth_array",
            
        ],
        "render_fps": 250,
    }

    def __init__(self, render_mode=None, **kwargs):
        print("[modelQ] loaded from", __file__, flush=True)
        utils.EzPickle.__init__(self, **kwargs)
        observation_space = Box(low=-np.inf, high=np.inf, shape=(52,), dtype=np.float64)
        model_path = os.path.abspath("Gripper/DPALI-Q-pickup.xml")
        self.lifted_counter = 0 
        self.lifted_reward_given = False  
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
            np.linalg.norm(self.get_body_com("Hard_tip_Power_L") - self.get_body_com("object0")),
            np.linalg.norm(self.get_body_com("Hard_tip_Power_R") - self.get_body_com("object0")),]

        reward += sum([max(0, 0.03 - d) * 0.1 for d in tip_to_obj_site])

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

        if n_contact >= 2: 
            if 0.025 > object_center[2] >= 0.023:
                reward += 0.1
            if 0.028 > object_center[2] >= 0.025:
                reward += 0.3
            if object_center[2] >= 0.028:
                self.lifted_counter += 1
                reward += 0.5
                self.level += 1
            else:
                self.lifted_counter = 0

            ##lift for 2sec = final reward
            if (d_obj <= 0.02 and self.lifted_counter >= 100 and not self.lifted_reward_given):
                reward += 200
                self.lifted_reward_given = True
                terminated = True
                print(f"Reached target with lift: {object_center[2]}")
        else:
            reward += -0.1  

        drop_z_threshold = 0.015
        if object_pos[2] < drop_z_threshold:
            
            reward += -10


        a = np.clip(a, self.action_space.low, self.action_space.high)
        ctrl = self.act_mid + a * self.act_range
        ctrl = np.clip(ctrl, self.ctrl_low, self.ctrl_high)
        self.do_simulation(ctrl, self.frame_skip)

        ob = self._get_obs().astype(np.float32)

        if self.current_step >= self.max_steps-1:
            truncated = True
        if object_pos[2] < drop_z_threshold:
            terminated = True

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
        self.lifted_counter = 0   
        self.lifted_reward_given = False  
        self.level = 0
        return self._get_obs()
    def get_site_pos(self, name):
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
        return self.data.site_xpos[site_id]
    def _get_obs(self):
        return np.concatenate(
            [
                self.data.qpos.flat[:17],
                self.data.qvel.flat[:17],
                self.get_body_com("Hard_tip_L"),
                self.get_body_com("Hard_tip_R"),
                self.get_body_com("Hard_tip_Power_L"),
                self.get_body_com("Hard_tip_Power_R"),
                self.get_body_com("object0"),
                self.get_body_com("target:show_ori"),
            ]
        )
