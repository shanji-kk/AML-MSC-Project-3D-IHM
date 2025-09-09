import mujoco
import numpy as np
import time
import mujoco.viewer

MODEL_PATH = 'Gripper/DPALI-Worked.xml'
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

def in_workspace(theta_p, theta_d,l1, l2, dl, l3, dm, thp_min, thp_max, thd_min, thd_max):
    def F(la, lb, lc, dm, thetap, thetad):
        return (dm**2 + la**2 - lc**2 + lb**2+ 2*la*dm*np.cos(thetap)+ 2*lb*dm*np.cos(thetad)- 2*la*lb*np.cos(thetad - thetap))
    return (F(l1+l2, dl, l3, dm, theta_p, theta_d) >= 0 and
            F(l1, dl+l2, l3, dm, theta_p, theta_d) >= 0 and
            thp_min <= theta_p <= thp_max and
            thd_min <= theta_d <= thd_max
    )

def compute_object_rotation(theta1, r_tip, w_obj):
    R = w_obj / 2.0
    return theta1 + np.arctan2(2 * r_tip * theta1, R)

mujoco.mj_forward(model, data)
for _ in range(200):
    mujoco.mj_step(model, data)
objectpos_init = body_pos('object0')
print(f">>> initial object0 : X={objectpos_init[0]:.6f}, Y={objectpos_init[1]:.6f}")


OL = body_pos('robot0:Back_Link_L')
AL = body_pos('robot0:Short_Link_L')
BL = body_pos('robot0:Long_Link_L')
CL = connect_pos('Connect_L')
ML = body_pos('robot0:Front_Link_L')
gidL = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, b'Hard_tip_L')
DL = data.geom_xpos[gidL].copy()

OR = body_pos('robot0:Back_Link_R')
BR = body_pos('robot0:Long_Link_R')
CR = connect_pos('Connect_R')
MR = body_pos('robot0:Front_Link_R')
gidR = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, b'Hard_tip_R')
DR = data.geom_xpos[gidR].copy()

l1 = np.linalg.norm(OL - AL)
l2 = np.linalg.norm(AL - BL)
l3 = np.linalg.norm(CL - ML)
df = np.linalg.norm(BL - CL)
l4 = df + np.linalg.norm(DL - CL)
dm = np.linalg.norm(OL - ML)
theta_DCD = np.deg2rad(31.0795143)

phiM = np.deg2rad(72.65)
A_mat = np.array([[ np.cos(phiM),  np.sin(phiM)],
                  [-np.sin(phiM),  np.cos(phiM)]])
A_T   = A_mat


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
    # print(f">>> coordinate D X={CLx:.6f}, Y={CLy:.6f}")
    BL = CL + (df/(l4-df))*(CL - DL)
    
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

# def compute_tip_positions(obj_pos, w_obj, r_tip):
#     ox, oy = obj_pos
#     d = w_obj + 2 * r_tip
#     tip_L = np.array([ox - d/2, oy])
#     tip_R = np.array([ox + d/2, oy])
#     return tip_L, tip_R

def compute_tip_positions(obj_pos, w_obj, r_tip, theta1):
    # theta2 = compute_object_rotation(theta1, r_tip, w_obj)
    R = w_obj / 2.0
    A = np.array([-R,  0.0])
    B = np.array([R,   0.0])

    A_p = np.array([
        A[0] + R * (1 - np.cos(theta1)),
        A[1] + R * np.sin(theta1)
    ])
    B_p = np.array([
        B[0] - R * (1 - np.cos(theta1)),
        B[1] - R * np.sin(theta1)
        
    ])
    tip_A = obj_pos + A_p
    tip_B = obj_pos + B_p
    print(f"tip_A: {tip_A}, tip_B: {tip_B}")
    return tip_A, tip_B


object_width   = 0.04    
fingertip_rad  = 0.008   
objectpos      = body_pos('object0')
destination    = np.array([objectpos[0] -0.03, objectpos[1]+0.04 ])
print(f"destination: {destination}")
theta1 = 0
L, R = compute_tip_positions(destination, object_width, fingertip_rad,theta1)
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        t0 = time.time()
        mujoco.mj_step(model, data)
        with viewer.lock():
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(data.time % 2)
            viewer.opt.frame = mujoco.mjtFrame.mjFRAME_WORLD
        viewer.sync()

        OL = body_pos('robot0:Back_Link_L')    
        AL = body_pos('robot0:Short_Link_L')
        BL = body_pos('robot0:Long_Link_L')
        CL = connect_pos('Connect_L')
        ML = body_pos('robot0:Front_Link_L')
        OR  = body_pos('robot0:Back_Link_R')   
        AR  = body_pos('robot0:Short_Link_R')
        BR  = body_pos('robot0:Long_Link_R')
        CR  = connect_pos('Connect_R')
        MR  = body_pos('robot0:Front_Link_R')
        
        dxL, dyL = L[0] - OL[0], L[1] - OL[1]
        XpL, YpL = A_T.dot([dxL, dyL])
        tdL, tpL = inverse_kinematics_left(XpL, YpL)

        dxR, dyR = R[0] - OR[0], R[1] - OR[1]
        XpR, YpR = A_mat.dot([-dxR, dyR])
        tdR, tpR = inverse_kinematics_right(XpR, YpR)

        thdL_min, thdL_max = -1.85, 0.85
        thpL_min, thpL_max = -1.84, 1.01
        thpR_min, thpR_max = -1.01, 1.84
        thdR_min, thdR_max = -0.85, 1.85
        if not in_workspace(tpL, tdL, l1, l2, df, l3, dm, thpL_min, thpL_max, thdL_min, thdL_max):
            print("Left tip IK out of workspace")
        
        if not in_workspace(tpR, tdR, l1, l2, df, l3, dm, thpR_min, thpR_max, thdR_min, thdR_max):
            print("Right tip IK out of workspace")

        data.ctrl[0] = tpR
        data.ctrl[1] = tdR
        data.ctrl[2] = tdL
        data.ctrl[3] = tpL
        mujoco.mj_step(model, data)
        objectpos      = body_pos('object0')
        
        # print(f"Object position: X={objectpos[0]:.6f}, Y={objectpos[1]:.6f}")
        # print(f"left  (X,Y)=({L[0]:.6f}, {L[1]:.6f}) = θd={tdL:.6f}, θp={tpL:.6f}  |  "
        #   f"right (X,Y)=({R[0]:.3f},{R[1]:.3f}) θp={tpR:.3f}, θd={tdR:.3f}")

