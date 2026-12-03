"""Pure helpers for input freshness, filtering and bounded command updates."""
import numpy as np
from scipy.spatial.transform import Rotation


def validate_tuning(p):
    for k in ('target_distance','control_hz','gain','damping','max_joint_rate',
              'marker_timeout','state_timeout','detected_timeout','max_input_skew',
              'min_marker_depth','max_marker_depth'):
        if not np.isfinite(p[k]) or p[k] <= 0:
            raise ValueError('invalid '+k)
    if not p['min_marker_depth'] < p['target_distance'] < p['max_marker_depth']:
        raise ValueError('target_distance outside configured depth interval')
    a = np.asarray(p.get('max_joint_accel', [0., 0.]), float)
    if a.shape != (2,) or not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError('invalid max_joint_accel')
    s = np.asarray(p.get('joint_rate_scale', [1., 1.]), float)
    if s.shape != (2,) or not np.all(np.isfinite(s)) or np.any(s <= 0):
        raise ValueError('invalid joint_rate_scale')
    for k in ('weights','deadband'):
        a = np.asarray(p[k], float)
        if a.shape != (3,) or not np.all(np.isfinite(a)) or np.any(a < 0):
            raise ValueError('invalid '+k)
    if min(p['weights']) <= 0 or p['gain'] > 1 or not 0 < p['filter_alpha'] <= 1:
        raise ValueError('invalid gain, weights or filter_alpha')
    # Only meant to absorb motor overshoot at a limit, not to widen the range.
    tol = p.get('joint_range_tolerance', 0.0)
    if not np.isfinite(tol) or not 0 <= tol <= 0.05:
        raise ValueError('invalid joint_range_tolerance (0 to 0.05 rad)')


class DetectionGate:
    """False clears pose; true alone never substitutes for a fresh valid pose."""
    def __init__(self):
        self.detected = None
        self.time = None
        self.last_loss = -float('inf')

    def update(self, detected, now):
        self.detected, self.time = bool(detected), now
        if not detected:
            self.last_loss = now

    def ready(self, now, timeout, pose_time):
        return (self.detected is True and self.time is not None
                and now-self.time <= timeout and pose_time > self.last_loss)


class MarkerFilter:
    """Filter marker pose in fixed base coordinates, not the moving optical frame."""
    def __init__(self):
        self.T = None

    def reset(self):
        self.T = None

    def update(self, T, alpha):
        if self.T is None or alpha == 1:
            self.T = T.copy()
        else:
            old = self.T.copy()
            delta = Rotation.from_matrix(old[:3,:3].T @ T[:3,:3]).as_rotvec()
            self.T[:3,:3] = old[:3,:3] @ Rotation.from_rotvec(alpha*delta).as_matrix()
            self.T[:3,3] = (1-alpha)*old[:3,3]+alpha*T[:3,3]
        return self.T.copy()


def limit_accel(cmd, last, last_vel, dt, max_accel):
    """Limit how fast the commanded joint speed may change (per joint, rad/s^2).

    A heavy joint jerks when the target speed flips between ticks; this ramps it.
    max_accel <= 0 disables the limit for that joint. Returns (cmd, new_vel).
    """
    cmd = np.asarray(cmd, float)
    if last is None or dt <= 0:
        return cmd, np.zeros_like(cmd)
    last = np.asarray(last, float); a = np.asarray(max_accel, float)
    vel = (cmd - last) / dt
    dv = np.clip(vel - last_vel, -a*dt, a*dt)
    vel = np.where(a > 0, last_vel + dv, vel)
    return last + vel*dt, vel


def limit_command(cmd, q, last, lower, upper, max_step):
    """Bound target relative to feedback and previous issued target."""
    q, cmd = np.asarray(q), np.asarray(cmd)
    lo, hi = np.maximum(lower, q-max_step), np.minimum(upper, q+max_step)
    if last is not None:
        last = np.asarray(last, float)
        lo, hi = np.maximum(lo,last-max_step), np.minimum(hi,last+max_step)
    if np.any(lo > hi):
        raise ValueError('feedback/command mismatch; inspect tracking')
    if not np.all(np.isfinite(cmd)):
        raise ValueError('nonfinite command')
    return np.clip(cmd,lo,hi)
