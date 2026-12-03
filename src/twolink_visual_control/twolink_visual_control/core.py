"""Pure numerical 2R visual servo model. SI units, radians, optical frame."""
import numpy as np
from scipy.spatial.transform import Rotation


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def transform(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def rz(a):
    return Rotation.from_euler('z', a).as_matrix()


def marker_transform(p, quat):
    p, quat = np.asarray(p, float), np.asarray(quat, float)
    if not np.all(np.isfinite(np.r_[p, quat])) or p[2] <= 0 or np.linalg.norm(quat) < 1e-8:
        raise ValueError('invalid marker pose')
    return transform(Rotation.from_quat(quat).as_matrix(), p)


class Model:
    def __init__(self, l1, h1, h2, camera_xyz, camera_rpy, joint_sign, joint_offset):
        self.l1, self.h1, self.h2 = l1, h1, h2
        self.camera_xyz = np.asarray(camera_xyz, float)
        self.sign, self.offset = np.asarray(joint_sign, float), np.asarray(joint_offset, float)
        # Camera body: x forward, y left, z up. Optical: x right, y down, z forward.
        optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
        self.R_mount = Rotation.from_euler('xyz', camera_rpy).as_matrix() @ optical
        if not np.all(np.isfinite(np.r_[l1, h1, h2, self.camera_xyz, camera_rpy, self.sign, self.offset])) or l1 <= 0 or not np.all(np.abs(self.sign) == 1):
            raise ValueError('invalid robot geometry')

    def fk(self, q):
        a, b = self.sign * np.asarray(q) + self.offset
        B_L1 = transform(rz(a), [0, 0, self.h1])
        L1_L2 = transform(rz(b), [self.l1, 0, self.h2])
        L2_C = transform(self.R_mount, self.camera_xyz)
        return B_L1 @ L1_L2 @ L2_C

    def ik(self, xy):
        """Analytic position IK for camera center, accounting for planar mount offset."""
        x, y = xy
        cx, cy = self.camera_xyz[:2]
        l2, beta = np.hypot(cx, cy), np.arctan2(cy, cx)
        if l2 < 1e-8:
            return []
        D = (x*x + y*y - self.l1**2 - l2**2)/(2*self.l1*l2)
        if abs(D) > 1 + 1e-9:
            return []
        answers = []
        for b_eff in [np.arccos(np.clip(D, -1, 1)), -np.arccos(np.clip(D, -1, 1))]:
            a = np.arctan2(y,x) - np.arctan2(l2*np.sin(b_eff), self.l1+l2*np.cos(b_eff))
            b = b_eff - beta
            answers.append((np.array([a,b])-self.offset)/self.sign)
        return answers


def normal_toward_camera(T_BM, camera_p):
    n = T_BM[:3, 2].copy()
    if np.dot(n, camera_p - T_BM[:3, 3]) < 0:
        n = -n
    return n


def residual(model, q, T_BM, n, distance):
    T = model.fk(q)
    p = T[:3,:3].T @ (T_BM[:3,3]-T[:3,3])
    desired = -n[:2]
    facing = T[:2,2]
    if min(np.linalg.norm(desired), np.linalg.norm(facing)) < 1e-6:
        raise ValueError('marker/camera has no usable horizontal facing direction')
    yaw = wrap(np.arctan2(facing[1],facing[0])-np.arctan2(desired[1],desired[0]))
    return np.array([p[0], p[2]-distance, yaw]), p


ALGORITHMS = ("ik", "dls", "hybrid")

def step(model, q, T_CM, distance, weights, damping, gain, max_step, lower, upper, deadband, algorithm="hybrid",
         range_tolerance=0.0):
    """One bounded update; analytic IK proposal + damped numerical error minimization.
    e = [horizontal optical offset (m), optical depth error (m), planar yaw error (rad)].
    The third residual is weighted because a 2R arm cannot satisfy 3 independent tasks.
    range_tolerance (rad): feedback this far outside [lower, upper] is still accepted,
    because a motor sent exactly to a limit settles slightly past it. Commands always
    stay inside [lower, upper].
    """
    if algorithm not in ALGORITHMS:
        raise ValueError("algorithm must be ik, dls or hybrid")
    q = np.asarray(q, float)
    lower, upper = np.asarray(lower), np.asarray(upper)
    if (not np.all(np.isfinite(q)) or np.any(q < lower - range_tolerance)
            or np.any(q > upper + range_tolerance)):
        raise ValueError('feedback outside configured joint range')
    T_BC = model.fk(q)
    T_BM = T_BC @ T_CM
    n = normal_toward_camera(T_BM, T_BC[:3,3])
    e, p = residual(model, q, T_BM, n, distance)
    if p[2] <= 0:
        raise ValueError('marker behind camera')
    w = np.asarray(weights, float)
    # "Stay" means hold the nearest in-range pose (q itself may be just past a limit).
    hold = np.clip(q, lower, upper)
    if np.all(np.abs(e) <= np.asarray(deadband)):
        return hold, e, p[1]
    # Step bounds around the in-range pose, so a q slightly past a limit never gives lo > hi.
    lo, hi = np.maximum(lower, hold-max_step), np.minimum(upper, hold+max_step)
    def score(x):
        er, pos = residual(model, x, T_BM, n, distance)
        if pos[2] <= 0:
            return np.inf
        return np.linalg.norm(w*er)
    candidates = [hold]
    # Ideal camera center at desired standoff along outward marker normal.
    if algorithm in ("ik", "hybrid"):
        target = T_BM[:3,3] + distance*n
        for ik in model.ik(target[:2]):
            near = q + wrap(ik-q)
            if np.all(near >= lower) and np.all(near <= upper):
                candidates.append(np.clip(q+gain*(near-q), lo, hi))
    # Numerical Jacobian of the actual residual, rather than independent XYZ pose IK.
    if algorithm in ("dls", "hybrid"):
        J = np.zeros((3,2))
        eps = 1e-5
        for j in range(2):
            d = np.zeros(2); d[j] = eps
            ep,_ = residual(model,q+d,T_BM,n,distance)
            em,_ = residual(model,q-d,T_BM,n,distance)
            delta = ep-em; delta[2] = wrap(delta[2])
            J[:,j] = delta/(2*eps)
        A = w[:,None]*J
        dq = -np.linalg.solve(A.T@A + damping**2*np.eye(2), A.T@(w*e))
        for scale in [1., .5, .25, .125]:
            candidates.append(np.clip(q+scale*gain*dq,lo,hi))
    best = min(candidates, key=lambda v: (score(v), np.linalg.norm(v-q)))
    return best, e, p[1]
