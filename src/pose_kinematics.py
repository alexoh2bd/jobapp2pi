"""
End-effector pose integration and delta → twist conversion.

Matches action semantics in embody.py:
  - Translation delta: metres (world/base frame).
  - Rotation delta: imaginary part of q_next × q_cur⁻¹ (quaternion xyzw).
"""

from __future__ import annotations

import numpy as np
from typing import Tuple

# ---------------------------------------------------------------------------
# Quaternion helpers (xyzw)
# ---------------------------------------------------------------------------


def _normalize_quat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / n


def quat_mult(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Hamilton product q ⊗ p (both xyzw)."""
    x1, y1, z1, w1 = q
    x2, y2, z2, w2 = p
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def quat_inv(q: np.ndarray) -> np.ndarray:
    """Inverse of unit quaternion (xyzw)."""
    x, y, z, w = q
    return np.array([-x, -y, -z, w], dtype=np.float64)


def quat_delta_imag_np(q_cur: np.ndarray, q_nxt: np.ndarray) -> np.ndarray:
    """Imaginary part of canonical q_delta = q_nxt × q_cur⁻¹ (w ≥ 0 so imag + w recovers q_delta)."""
    q_c = _normalize_quat(q_cur)
    q_n = _normalize_quat(q_nxt)
    q_delta = quat_mult(q_n, quat_inv(q_c))
    q_delta = _normalize_quat(q_delta)
    if q_delta[3] < 0:
        q_delta = -q_delta
    q_delta = _normalize_quat(q_delta)
    return q_delta[:3].astype(np.float64)


def imag_to_unit_quat_delta(imag: np.ndarray) -> np.ndarray:
    """Recover unit quaternion q_delta from its imaginary part (w ≥ 0)."""
    ix, iy, iz = np.asarray(imag, dtype=np.float64).reshape(3)
    s2 = ix * ix + iy * iy + iz * iz
    if s2 > 1.0 + 1e-6:
        # Numerical safety: project onto unit sphere in imag space then recompute w
        s = np.sqrt(s2)
        ix, iy, iz = ix / s, iy / s, iz / s
        s2 = 1.0
    w = np.sqrt(max(0.0, 1.0 - s2))
    return _normalize_quat(np.array([ix, iy, iz, w], dtype=np.float64))


def integrate_ee_pose(ee_cur: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """
    Apply 7-DoF delta to current EE pose (xyz + quat xyzw). Gripper channel is ignored.

    Returns ee_next (7,).
    """
    d = np.asarray(delta, dtype=np.float64).reshape(7)
    p = np.asarray(ee_cur, dtype=np.float64).reshape(7)

    t_next = p[:3] + d[:3]
    q_cur = _normalize_quat(p[3:7])
    q_delta = imag_to_unit_quat_delta(d[3:6])
    q_next = quat_mult(q_delta, q_cur)
    q_next = _normalize_quat(q_next)
    return np.concatenate([t_next, q_next])


def quat_xyzw_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) for quaternion xyzw, angle in radians."""
    q = _normalize_quat(q)
    x, y, z, w = q
    if w < 0:
        x, y, z, w = -x, -y, -z, -w
    v = np.array([x, y, z], dtype=np.float64)
    norm_v = np.linalg.norm(v)
    if norm_v < 1e-12:
        return np.zeros(3, dtype=np.float64)
    # angle = 2 * atan2(|v|, w)
    angle = 2.0 * np.arctan2(norm_v, w)
    return (angle / norm_v) * v


def delta_to_twist(delta: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert one EE delta (7,) to linear and angular velocity for duration dt.

    Linear: v = d_xyz / dt (m/s).
    Angular: omega = rotvec(q_delta) / dt (rad/s), with q_delta from imag part.
    """
    if dt <= 0:
        raise ValueError("dt must be positive")
    d = np.asarray(delta, dtype=np.float64).reshape(7)
    v = d[:3] / dt
    q_delta = imag_to_unit_quat_delta(d[3:6])
    rotvec = quat_xyzw_to_rotvec(q_delta)
    omega = rotvec / dt
    return v.astype(np.float64), omega.astype(np.float64)


def clamp_twist(
    v: np.ndarray,
    omega: np.ndarray,
    v_max: float,
    omega_max: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Scale down v and omega so norms do not exceed limits (component-wise cap)."""
    v = np.asarray(v, dtype=np.float64).reshape(3)
    omega = np.asarray(omega, dtype=np.float64).reshape(3)
    vn = np.linalg.norm(v)
    if vn > v_max > 0:
        v = v * (v_max / vn)
    on = np.linalg.norm(omega)
    if on > omega_max > 0:
        omega = omega * (omega_max / on)
    return v, omega
