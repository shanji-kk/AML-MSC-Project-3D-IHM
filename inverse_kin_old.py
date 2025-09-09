import mujoco
import numpy as np
import time
import mujoco.viewer

MODEL_PATH = 'Gripper/DPALI-Worked-Model-O-Push.xml'
model      = mujoco.MjModel.from_xml_path(MODEL_PATH)
data       = mujoco.MjData(model)

def body_pos(name):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name.encode())
    return data.xpos[bid].copy()

def connect_pos(name):
    eid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, name.encode())
    bid = model.eq_obj1id[eid]
    anchor = np.array(model.eq_data[eid][:3])
    R = data.xmat[bid].reshape(3,3)
    return data.xpos[bid] + R.dot(anchor)

def site_pos(name):
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name.encode())
    return data.site_xpos[sid].copy()

mujoco.mj_forward(model, data)
for _ in range(200):
    mujoco.mj_step(model, data)

OL = body_pos('robot0:Back_Link_L')    
AL = body_pos('robot0:Short_Link_L')
BL = body_pos('robot0:Long_Link_L')
CL = connect_pos('Connect_L')
ML = body_pos('robot0:Front_Link_L')
gidL = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, b'Hard_tip_L')
DL = data.geom_xpos[gidL].copy()

OR  = body_pos('robot0:Back_Link_R')    
AR  = body_pos('robot0:Short_Link_R')
BR  = body_pos('robot0:Long_Link_R')
CR  = connect_pos('Connect_R')
MR  = body_pos('robot0:Front_Link_R')
gidR= mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, b'Hard_tip_R')
DR  = data.geom_xpos[gidR].copy()

l1 = np.linalg.norm(OL - AL)           
l2 = np.linalg.norm(AL - BL)           
l3 = np.linalg.norm(CL - ML) 
lob = np.linalg.norm(OL - BL)          
df = np.linalg.norm(BL - CL)           
l4 = np.linalg.norm(BL - CL)+np.linalg.norm(DL - CL)          
dm = np.linalg.norm(OL - ML)           
theta_DCD = np.deg2rad(31.0795143)    

phiM_deg = 72.65
phiM     = np.deg2rad(phiM_deg)
A_mat    = np.array([[ np.cos(phiM),  np.sin(phiM)],
[-np.sin(phiM),  np.cos(phiM)]])
A_T      = A_mat


def inverse_kinematics_left(X, Y):
    alpha  = np.arctan2(Y,X - dm)
    Rval  = np.hypot(X - dm, Y)
    rDp   = l4 - df
    beta   = np.arccos(np.clip((l3**2 + Rval**2 - rDp**2)/(2*l3*Rval), -1, 1))
    theta_d     = alpha + beta

    CLx = dm + l3 * np.cos(theta_d)
    CLy = l3 * np.sin(theta_d)
    # print(f">>> coordinate D X={CLx:.6f}, Y={CLy:.6f}")

    
    # dx_C = CL[0] - OL[0]
    # dy_C = CL[1] - OL[1]
    # Cpx, Cpy = A_T.dot([dx_C, dy_C])
    
    ang_CD = np.arctan2(Y - CLy, X - CLx)
    ang_Dp = ang_CD + theta_DCD
    rDp   = l4 - df
    Xp     = CLx + rDp * np.cos(ang_Dp)
    Yp     = CLy + rDp * np.sin(ang_Dp)
    
    Rval  = np.hypot(Xp - dm, Yp)
    alpha  = np.arctan2(Yp,Xp - dm)
    beta   = np.arccos(np.clip((l3**2 + Rval**2 - rDp**2)/(2*l3*Rval), -1, 1))
    theta_d     = alpha + beta - np.pi/2
    
    gamma = np.arctan2(CLy, CLx)
    OBL   = np.linalg.norm(OL - BL)          
    OCL   = np.linalg.norm(CL - OL)
    delta  = np.arccos(np.clip((OBL**2 + OCL**2 - df**2)/(2*OBL*OCL), -1, 1))
    eps    = np.arccos(np.clip((l1**2 + OBL**2 - l2**2)/(2*l1*OBL), -1, 1))
    theta_p   = gamma+delta+eps - np.pi/2
    return theta_d, theta_p

def inverse_kinematics_right(X, Y):
    
    alpha  = np.arctan2(Y,X - dm)
    Rval  = np.hypot(X - dm, Y)
    rDp   = l4 - df
    beta   = np.arccos(np.clip((l3**2 + Rval**2 - rDp**2)/(2*l3*Rval), -1, 1))
    theta_d     = alpha + beta

    CRx = dm + l3 * np.cos(theta_d)
    CRy = l3 * np.sin(theta_d)

    
    # dx_C  = CR[0] - OR[0]
    # dy_C  = CR[1] - OR[1]
    # Cpx, Cpy = A_T.dot([-dx_C, dy_C])

    

    ang_CD = np.arctan2(Y - CRy, X - CRx)
    ang_Dp = ang_CD + theta_DCD
    rDp    = l4 - df
    Xp     = CRx + rDp * np.cos(ang_Dp)
    Yp     = CRy + rDp * np.sin(ang_Dp)

    Rval   = np.hypot(Xp - dm, Yp)
    alpha  = np.arctan2(Yp, Xp - dm)
    beta   = np.arccos(np.clip((l3**2 + Rval**2 - rDp**2)/(2*l3*Rval), -1, 1))
    theta_d= alpha + beta - np.pi/2

    gamma  = np.arctan2(CRy, CRx)
    OBR     = np.linalg.norm(OR - BR)
    OCR     = np.linalg.norm(CR - OR)
    delta  = np.arccos(np.clip((OBR**2 + OCR**2 - df**2)/(2*OBR*OCR), -1, 1))
    eps    = np.arccos(np.clip((l1**2 + OBR**2 - l2**2)/(2*l1*OBR), -1, 1))
    theta_p= gamma + delta + eps - np.pi/2

    return -theta_d, -theta_p

# def tip_pos(target):
#     tipL = target[0]-0.027986, target[1]
#     tipR = target[0]+0.028, target[1]
#     return tipL, tipR

def compute_tip_positions(obj_pos, w_obj, r_tip):
    ox, oy = obj_pos
    d = w_obj + 2 * r_tip
    tip_L = np.array([ox - d/2, oy])
    tip_R = np.array([ox + d/2, oy])
    return tip_L, tip_R

objectpos = body_pos('object0')
ox, oy = objectpos[0], objectpos[1]
destination = np.array([ox-0.02, oy+0.02])  
fingertip_rad = 0.008
object_width = 0.04 
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        t0 = time.time()
        mujoco.mj_step(model, data)
        with viewer.lock():
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(data.time % 2)
            viewer.opt.frame = mujoco.mjtFrame.mjFRAME_WORLD
            # viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
        viewer.sync()
        
        gidL = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, b'Hard_tip_L')
        DL = data.geom_xpos[gidL].copy()
        pL = data.geom_xpos[gidL].copy()
        gidR = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, b'Hard_tip_R')
        DR = data.geom_xpos[gidR].copy()
        # L,R = tip_pos(destination)
        L,R = compute_tip_positions(destination, object_width, fingertip_rad)

        # print(L,R)
        posL = -0.46,0.12
        dxL,dyL = posL[0] - OL[0], posL[1] - OL[1]
        XpL, YpL = A_T.dot([dxL, dyL])
        tdL, tpL = inverse_kinematics_left(XpL, YpL)

        posR = R
        dxR, dyR = posR[0]-OR[0], posR[1]-OR[1]
        XpR, YpR = A_mat.dot([-dxR, dyR])
        tdR, tpR = inverse_kinematics_right(XpR, YpR)
        obj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object0")
        target_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target:show_ori")

        object_quat = data.xquat[obj_id]
        target_quat = data.xquat[target_id]

        quat_dot = abs(np.dot(object_quat, target_quat))
        quat_dot = np.clip(quat_dot, -1.0, 1.0)
        ang_diff = 2 * np.arccos(quat_dot)
        
        object_pos = body_pos("object0")
        target_pos = body_pos("target:show_ori")
        d_obj = np.linalg.norm(object_pos - target_pos)
        print(f"distance diff: {d_obj:.6f}")

        # data.ctrl[0] = tpR
        # data.ctrl[1] = tdR
        # data.ctrl[2] = tdL
        # data.ctrl[3] = tpL
        # print(f"left  (X,Y)=({DL[0]:.6f}, {DL[1]:.6f}) = θd={tdL:.6f}, θp={tpL:.6f}  |  "
        #     f"right (X,Y)=({posR[0]:.3f},{posR[1]:.3f}) θp={tpR:.3f}, θd={tdR:.3f}")
        # print(tdR, tpR, tdL, tpL)
        # print(pL)
      
