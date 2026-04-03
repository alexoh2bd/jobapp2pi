"""Round-trip and twist tests for pose_kinematics (matches embody action semantics)."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from pose_kinematics import (
    delta_to_twist,
    imag_to_unit_quat_delta,
    integrate_ee_pose,
    quat_delta_imag_np,
    quat_mult,
)


def _random_unit_quat(rng: np.random.Generator) -> np.ndarray:
    q = rng.standard_normal(4)
    return q / np.linalg.norm(q)


class TestPoseKinematics(unittest.TestCase):
    def test_quat_delta_round_trip(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(200):
            p_cur = rng.standard_normal(3)
            q_cur = _random_unit_quat(rng)
            q_nxt = _random_unit_quat(rng)
            p_nxt = p_cur + rng.standard_normal(3) * 0.05

            ee_cur = np.concatenate([p_cur, q_cur])
            ee_nxt = np.concatenate([p_nxt, q_nxt])

            delta_xyz = ee_nxt[:3] - ee_cur[:3]
            delta_rot = quat_delta_imag_np(ee_cur[3:7], ee_nxt[3:7])
            delta = np.concatenate([delta_xyz, delta_rot, np.zeros(1)])

            ee_integrated = integrate_ee_pose(ee_cur, delta)

            np.testing.assert_allclose(
                ee_integrated[:3], ee_nxt[:3], rtol=1e-5, atol=1e-6
            )
            q_i = ee_integrated[3:7]
            q_t = ee_nxt[3:7]
            d1 = np.linalg.norm(q_i - q_t)
            d2 = np.linalg.norm(q_i + q_t)
            self.assertLess(min(d1, d2), 1e-5)

    def test_imag_recovers_relative_quat(self) -> None:
        rng = np.random.default_rng(1)
        for _ in range(100):
            q_cur = _random_unit_quat(rng)
            q_nxt = _random_unit_quat(rng)
            imag = quat_delta_imag_np(q_cur, q_nxt)
            q_d = imag_to_unit_quat_delta(imag)
            q_rec = quat_mult(q_d, q_cur)
            q_rec = q_rec / np.linalg.norm(q_rec)
            q_nxt_n = q_nxt / np.linalg.norm(q_nxt)
            d1 = np.linalg.norm(q_rec - q_nxt_n)
            d2 = np.linalg.norm(q_rec + q_nxt_n)
            self.assertLess(min(d1, d2), 1e-6)

    def test_delta_to_twist_small_angle(self) -> None:
        dt = 0.1
        d = np.array([0.01, 0.02, -0.03, 0.0, 0.0, 0.0, 0.0])
        v, w = delta_to_twist(d, dt)
        np.testing.assert_allclose(v, d[:3] / dt)
        np.testing.assert_allclose(w, 0.0, atol=1e-9)

    def test_delta_to_twist_finite(self) -> None:
        dt = 0.2
        d = np.array([0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0])
        v, w = delta_to_twist(d, dt)
        self.assertTrue(np.all(np.isfinite(v)) and np.all(np.isfinite(w)))


if __name__ == "__main__":
    unittest.main()
