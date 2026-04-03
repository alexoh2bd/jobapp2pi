"""
Kinova Gen3 Kortex TCP client: twist commands, gripper, measured pose.

Requires the Kinova ``kortex_api`` wheel (install from Kinova developer docs).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Generator

import numpy as np

# ---------------------------------------------------------------------------
# Kinova Pose (x,y,z, theta_x, theta_y, theta_z degrees) <-> EE (7,) xyz+quat xyzw
# ---------------------------------------------------------------------------


def kinova_pose_to_ee7(pose) -> np.ndarray:
    """Convert Base_pb2 Cartesian pose (Euler degrees) to (7,) numpy xyz + quat xyzw."""
    from scipy.spatial.transform import Rotation as R

    t = np.array([pose.x, pose.y, pose.z], dtype=np.float64)
    rot = R.from_euler(
        "xyz",
        [pose.theta_x, pose.theta_y, pose.theta_z],
        degrees=True,
    )
    q = rot.as_quat()  # xyzw
    return np.concatenate([t, q])


def ee7_to_kinova_pose(ee: np.ndarray, pose_msg) -> None:
    """Fill Base_pb2 Pose from (7,) xyz + quat xyzw."""
    from scipy.spatial.transform import Rotation as R

    ee = np.asarray(ee, dtype=np.float64).reshape(7)
    pose_msg.x = float(ee[0])
    pose_msg.y = float(ee[1])
    pose_msg.z = float(ee[2])
    rot = R.from_quat(ee[3:7])
    ex, ey, ez = rot.as_euler("xyz", degrees=True)
    pose_msg.theta_x = float(ex)
    pose_msg.theta_y = float(ey)
    pose_msg.theta_z = float(ez)


@dataclass
class KortexConnectionConfig:
    ip: str = "192.168.1.10"
    tcp_port: int = 10000
    username: str = "admin"
    password: str = "admin"


def _require_kortex_api():
    try:
        from kortex_api.RouterClient import RouterClient  # noqa: F401
        from kortex_api.SessionManager import SessionManager  # noqa: F401
        from kortex_api.TCPTransport import TCPTransport  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "Install the Kinova Kortex Python API wheel (kortex_api). "
            "See https://docs.kinovarobotics.com/getting_started/installation.html"
        ) from e


class KortexBaseClient:
    """Thin wrapper around BaseClient: twist, gripper, Cartesian pose."""

    def __init__(self, router, base) -> None:
        self._router = router
        self._base = base

    @property
    def base(self):
        return self._base

    def select_operating_mode_jog_manual(self) -> None:
        from kortex_api.autogen.messages import Base_pb2, Common_pb2

        mode = Common_pb2.ModeSelection()
        mode.operating_mode = Base_pb2.OPERATING_MODE_JOG_MANUAL
        self._base.SelectOperatingMode(mode)

    def send_twist(
        self,
        linear_m_s: np.ndarray,
        angular_rad_s: np.ndarray,
        *,
        reference_frame: int,
        duration_seconds: float = 0.0,
    ) -> None:
        """Send Cartesian twist (tool or base frame per ``reference_frame``)."""
        from kortex_api.autogen.messages import Base_pb2

        lin = np.asarray(linear_m_s, dtype=np.float64).reshape(3)
        ang = np.asarray(angular_rad_s, dtype=np.float64).reshape(3)
        command = Base_pb2.TwistCommand()
        command.reference_frame = reference_frame
        # 0 = continuous twist until next command (Kinova examples)
        command.duration = 0 if duration_seconds <= 0 else int(duration_seconds * 1000)
        twist = command.twist
        twist.linear_x = float(lin[0])
        twist.linear_y = float(lin[1])
        twist.linear_z = float(lin[2])
        twist.angular_x = float(ang[0])
        twist.angular_y = float(ang[1])
        twist.angular_z = float(ang[2])
        self._base.SendTwistCommand(command)

    def stop(self) -> None:
        self._base.Stop()

    def get_measured_cartesian_pose(self):
        return self._base.GetMeasuredCartesianPose()

    def measured_pose_to_ee7(self) -> np.ndarray:
        """Current TCP pose as (7,) xyz + quat xyzw (base frame)."""
        pose = self.get_measured_cartesian_pose()
        return kinova_pose_to_ee7(pose)

    def send_gripper_normalized(self, g: float) -> None:
        """Map training gripper [-1, 1] to finger position [0, 1]."""
        from kortex_api.autogen.messages import Base_pb2

        g = float(np.clip(g, -1.0, 1.0))
        pos = (g + 1.0) * 0.5
        cmd = Base_pb2.GripperCommand()
        cmd.mode = Base_pb2.GRIPPER_POSITION
        finger = cmd.gripper.finger.add()
        finger.finger_identifier = 1
        finger.value = pos
        self._base.SendGripperCommand(cmd)


@contextmanager
def kortex_tcp_session(
    cfg: KortexConnectionConfig,
) -> Generator[KortexBaseClient, None, None]:
    """Context manager: TCP connect, optional login session, yield ``KortexBaseClient``."""
    _require_kortex_api()
    from kortex_api.RouterClient import RouterClient, RouterClientSendOptions
    from kortex_api.SessionManager import SessionManager
    from kortex_api.TCPTransport import TCPTransport
    from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
    from kortex_api.autogen.messages import Session_pb2

    transport = TCPTransport()
    router = RouterClient(transport, RouterClient.basicErrorCallback)
    transport.connect(cfg.ip, cfg.tcp_port)
    session_manager = None
    try:
        if cfg.username:
            session_info = Session_pb2.CreateSessionInfo()
            session_info.username = cfg.username
            session_info.password = cfg.password
            session_info.session_inactivity_timeout = 10000
            session_info.connection_inactivity_timeout = 2000
            session_manager = SessionManager(router)
            session_manager.CreateSession(session_info)

        base = BaseClient(router)
        yield KortexBaseClient(router, base)
    finally:
        if session_manager is not None:
            opts = RouterClientSendOptions()
            opts.timeout_ms = 1000
            session_manager.CloseSession(opts)
        transport.disconnect()


def default_reference_frame_base():
    from kortex_api.autogen.messages import Base_pb2

    return Base_pb2.CARTESIAN_REFERENCE_FRAME_BASE


def default_reference_frame_tool():
    from kortex_api.autogen.messages import Base_pb2

    return Base_pb2.CARTESIAN_REFERENCE_FRAME_TOOL
