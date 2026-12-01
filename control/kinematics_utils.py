"""Stateless helpers for the arm: constants, the gripper's geometry and the commands sent to the position actuators
through sim.data.ctrl and sim.step. The inverse kinematics that uses them is the Kinematics class in
control/kinematics.py.

Frames: positions in the base frame (= MuJoCo world here, x forward, y left, z up, m). The gripper's approach axis is
link6's +z; the fingers close along link6's y; "yaw" is the direction of link6's x in the horizontal plane."""
from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:                   # only for the type hints: importing env sets MUJOCO_GL
    from env import Sim

ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
HOME = np.array([0.0, 1.2, -1.3, 0.0, 1.0, 0.0])     # env/world.py: the arm's pose at the start of every scene
TCP_OFFSET = np.array([0.0, 0.0, 0.12])               # m, centre between the fingertips in link6's frame
GRIPPER_OPEN, GRIPPER_CLOSED = 0.035, 0.0             # ctrl[6]: half of the opening, m
STEP_DT = 0.002                                       # s, one sim.step


# ---------------------------------------------------------------- gripper geometry

def top_down_orientation(yaw: float) -> np.ndarray:
    """Rotation of a gripper pointing down (link6 z = world -z) whose x axis points at `yaw` in the horizontal plane.
    (At HOME the gripper is not down: it is tilted by about 43 degrees.)"""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.column_stack([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


def tcp_pose(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
    """Current gripper pose: (position of the centre between the fingertips, rotation of link6), base frame."""
    b = model.body("link6").id
    R = data.xmat[b].reshape(3, 3)
    return data.xpos[b] + R @ TCP_OFFSET, R.copy()        # a copy: data.xmat changes as the arm moves


def tilt(R: np.ndarray) -> float:
    """Angle (rad) between the gripper's approach axis and the vertical pointing down."""
    return float(np.arccos(np.clip(-R[2, 2], -1.0, 1.0)))


def rotation_angle(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Angle (rad) of the rotation between two orientations."""
    return float(np.arccos(np.clip((np.trace(R_a.T @ R_b) - 1) / 2, -1.0, 1.0)))


def quat_from_mat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z), MuJoCo's convention."""
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


# ---------------------------------------------------------------- commands to the robot

def move_joints(sim: Sim, q_goal: np.ndarray, duration: float = 1.0, tol: float = 2e-3,
                max_wait: float = 1.0) -> float:
    """Moves the arm to q_goal along a smooth (cubic) joint trajectory of `duration` s, then waits until every joint
    is within `tol` rad of the goal, or max_wait s. Returns the remaining largest joint error (rad)."""
    m, d = sim.model, sim.data
    qadr = [m.joint(j).qposadr[0] for j in ARM_JOINTS]
    q0, q_goal = d.qpos[qadr].copy(), np.asarray(q_goal, float)
    n = max(1, int(round(duration / STEP_DT)))
    for k in range(1, n + 1):
        s = k / n
        d.ctrl[:6] = q0 + (3 * s**2 - 2 * s**3) * (q_goal - q0)
        sim.step(1)
    for _ in range(int(max_wait / STEP_DT / 5)):
        if np.abs(d.qpos[qadr] - q_goal).max() < tol:
            break
        sim.step(5)
    return float(np.abs(d.qpos[qadr] - q_goal).max())


def move_through(sim: Sim, waypoints: np.ndarray, duration: float = 1.0, tol: float = 2e-3,
                 max_wait: float = 1.0) -> float:
    """Moves the arm through joint waypoints (n, 6), the first being the current angles, in one smooth (cubic) motion
    of `duration` s: the position along the waypoints follows the cubic profile, and the angles are interpolated
    linearly between consecutive waypoints. Then waits until every joint is within `tol` rad of the last waypoint,
    or max_wait s. Returns the remaining largest joint error (rad)."""
    m, d = sim.model, sim.data
    qadr = [m.joint(j).qposadr[0] for j in ARM_JOINTS]
    qs = np.asarray(waypoints, float)
    n = max(1, int(round(duration / STEP_DT)))
    for k in range(1, n + 1):
        s = k / n
        u = (3 * s**2 - 2 * s**3) * (len(qs) - 1)
        i = min(int(u), len(qs) - 2)
        d.ctrl[:6] = qs[i] + (u - i) * (qs[i + 1] - qs[i])
        sim.step(1)
    for _ in range(int(max_wait / STEP_DT / 5)):
        if np.abs(d.qpos[qadr] - qs[-1]).max() < tol:
            break
        sim.step(5)
    return float(np.abs(d.qpos[qadr] - qs[-1]).max())


def set_gripper(sim: Sim, opening: float, wait: float = 0.4) -> None:
    """Sets ctrl[6] (half of the opening, 0 closed .. 0.035 open) and lets the fingers move for `wait` s."""
    sim.data.ctrl[6] = opening
    sim.step(int(round(wait / STEP_DT)))
