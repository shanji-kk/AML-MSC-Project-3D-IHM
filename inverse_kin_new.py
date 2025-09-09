import mujoco
import numpy as np
import time
import mujoco.viewer

MODEL_PATH = 'Gripper/DPALI-rotate.xml'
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
    DL = np.array([X,Y])
    alpha  = np.arctan2(Y,X - dm)
    Rval  = np.hypot(X - dm, Y)
    rDp   = l4 - df
    beta   = np.arccos(np.clip((l3**2 + Rval**2 - rDp**2)/(2*l3*Rval), -1, 1))
    theta_d     = alpha + beta

    CLx = dm + l3 * np.cos(theta_d)
    CLy = l3 * np.sin(theta_d)
    CL = np.array([CLx, CLy])
    BL = CL + (df/(l4-df))*(CL - DL)
    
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

    normC = np.hypot(CL[0], CL[1])
    normB = np.hypot(BL[0], BL[1])
    delta  = np.arccos(np.clip((normB**2 + normC**2 - df**2)/(2*normB*normC), -1, 1))
    eps    = np.arccos(np.clip((l1**2 + normB**2 - l2**2)/(2*l1*normB), -1, 1))
    theta_p   = gamma+delta+eps - np.pi/2
    return theta_d, theta_p

# def inverse_kinematics_right(X, Y):
    
    alpha  = np.arctan2(Y,X - dm)
    Rval  = np.hypot(X - dm, Y)
    rDp   = l4 - df
    beta   = np.arccos(np.clip((l3**2 + Rval**2 - rDp**2)/(2*l3*Rval), -1, 1))
    theta_d     = alpha + beta

    CRx = dm + l3 * np.cos(theta_d)
    CRy = l3 * np.sin(theta_d)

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
def inverse_kinematics_right(X, Y):
    alpha = np.arctan2(Y, X - dm)
    Rval  = np.hypot(X - dm, Y)
    rDp   = l4 - df
    beta  = np.arccos(np.clip((l3**2 + Rval**2 - rDp**2)/(2*l3*Rval), -1, 1))
    theta_d = alpha + beta

    Cx = dm + l3 * np.cos(theta_d)
    Cy = l3 * np.sin(theta_d)
    gamma = np.arctan2(Cy, Cx)

    Dl = df
    Bx = Cx + (Dl/(l4 - Dl)) * (Cx - X)
    By = Cy + (Dl/(l4 - Dl)) * (Cy - Y)

    normB = np.hypot(Bx, By)
    normC = np.hypot(Cx, Cy)

    cos_delta = np.clip((normB**2 + normC**2 - Dl**2)/(2*normB*normC), -1, 1)
    delta = np.arccos(cos_delta)

    cos_eps = np.clip((l1**2 + normB**2 - l2**2)/(2*l1*normB), -1, 1)
    eps = np.arccos(cos_eps)

    ang_CD = np.arctan2(Y - Cy, X - Cx)
    ang_Dp = ang_CD + theta_DCD
    Xp = Cx + rDp * np.cos(ang_Dp)
    Yp = Cy + rDp * np.sin(ang_Dp)

    Rval = np.hypot(Xp - dm, Yp)
    alpha = np.arctan2(Yp, Xp - dm)
    beta  = np.arccos(np.clip((l3**2 + Rval**2 - rDp**2)/(2*l3*Rval), -1, 1))
    theta_d2 = alpha + beta - np.pi/2

    theta_p = gamma + delta + eps - np.pi/2

    return -theta_d2, -theta_p


def tip_pos(target):
    tipL = target[0]-0.027986, target[1]
    tipR = target[0]+0.028, target[1]
    return tipL, tipR

object = body_pos('object0')
ox, oy = object[0], object[1]
        
destination = np.array([ox+0.2, oy])  

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        t0 = time.time()
        mujoco.mj_step(model, data)
        with viewer.lock():
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(data.time % 2)
            viewer.opt.frame = mujoco.mjtFrame.mjFRAME_WORLD
            # viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
        viewer.sync()
        object = body_pos('object0')
        ox, oy = object[0], object[1]
        OL = body_pos('robot0:Back_Link_L')    
        AL = body_pos('robot0:Short_Link_L')
        BL = body_pos('robot0:Long_Link_L')
        CL = connect_pos('Connect_L')
        ML = body_pos('robot0:Front_Link_L')
        gidL = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, b'Hard_tip_L')
        DL = data.geom_xpos[gidL].copy()
        
        
        posL = data.geom_xpos[gidL].copy()
        posL = -0.050001, 0.114854
        dxL,dyL = posL[0] - OL[0], posL[1] - OL[1]
        XpL, YpL = A_T.dot([dxL, dyL])
        tdL, tpL = inverse_kinematics_left(XpL, YpL)
        
        OR  = body_pos('robot0:Back_Link_R')   
        AR  = body_pos('robot0:Short_Link_R')
        BR  = body_pos('robot0:Long_Link_R')
        CR  = connect_pos('Connect_R')
        MR  = body_pos('robot0:Front_Link_R')
        gidR= mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, b'Hard_tip_R')
        DR  = data.geom_xpos[gidR].copy()
        posR = data.geom_xpos[gidR].copy()  
        posR = 0.050001, 0.114854
        dxR, dyR = posR[0]-OR[0], posR[1]-OR[1]
        XpR, YpR = A_mat.dot([-dxR, dyR])
        tdR, tpR = inverse_kinematics_right(XpR, YpR)
        object_pos = body_pos('object0')
        target_pos = body_pos('target:show_ori')
        d_obj = np.linalg.norm(object_pos - target_pos)
        
        obj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object0")
        target_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target:show_ori")
        object_quat = data.xquat[obj_id]
        target_quat = data.xquat[target_id]
        quat_dot = abs(np.dot(object_quat, target_quat))
        quat_dot = np.clip(quat_dot, -1.0, 1.0)
        ang_diff = 2 * np.arccos(quat_dot)
        ang_diff  = ang_diff/ np.pi
        print(ang_diff)
        # print(posL)
        # L,R = tip_pos(destination)
        # print(f"left  (X,Y)=({posL[0]:.6f}, {posL[1]:.6f}) = θd={tdL:.6f}, θp={tpL:.6f}  |  "
        #     f"right (X,Y)=({posR[0]:.3f},{posR[1]:.3f}) θp={tpR:.3f}, θd={tdR:.3f}")
        # print(f"object (X,Y)=({ox:.3f},{oy:.3f})")

        