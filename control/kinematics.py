"""Arm kinematics with MuJoCo's own tools: forward kinematics (mj_kinematics) and inverse kinematics, from a gripper
pose (centre between the fingertips, base frame) to the six joint angles.

Inverse kinematics is a bounded nonlinear least-squares problem solved with mujoco.minimize.least_squares
(Levenberg-Marquardt, the approach of MuJoCo's IK tutorial), with analytic Jacobians (mj_jac, mjd_subQuat).
No external IK library. Constants and stateless helpers are in control/kinematics_utils.py."""
from __future__ import annotations

import io

import mujoco
import numpy as np
from mujoco import minimize

from control.kinematics_utils import ARM_JOINTS, HOME, top_down_orientation, quat_from_mat, rotation_angle, tcp_pose


class Kinematics:
    """Forward and inverse kinematics of the six arm joints, on a private copy of MjData (the simulation's data is
    never touched).

    Inverse kinematics. Unknowns: the six joint angles, within the joints' ranges (box bounds). Residual, minimised
    in least squares:
        TCP position error (m)                                    weight 1
        TCP orientation error (rotation vector, rad)              weight orientation_cost
        distance of the joints from HOME (rad)                    weight posture_cost (keeps the solution regular)
    The pose is therefore a soft goal: where it is out of reach (e.g. pointing straight down high above the table,
    joint5 stops at +-1.22 rad) the solver returns the closest compromise, and solve() reports how far it is.
    A low orientation_cost keeps the position exact and lets the gripper tilt; a high one (e.g. 0.5) keeps it
    vertical, for the grasp pose low over the object where the exact pose is reachable. Check the returned errors."""

    def __init__(self, model: mujoco.MjModel, orientation_cost: float = 0.03, posture_cost: float = 1e-3) -> None:
        """Works on its own MjData copy of `model` (the simulation's state is never touched). orientation_cost and
        posture_cost: default weights of the orientation and posture residuals (see solve)."""
        self.model = model
        self.data = mujoco.MjData(model)
        self.qadr = np.array([model.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.dadr = np.array([model.joint(j).dofadr[0] for j in ARM_JOINTS])
        self.bounds = [model.jnt_range[self.qadr, 0].copy(), model.jnt_range[self.qadr, 1].copy()]
        self.body = model.body("link6").id
        self.orientation_cost = orientation_cost
        self.posture_cost = posture_cost

    def forward(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward kinematics: (TCP position, link6 rotation) in the base frame for the six joint angles q."""
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        return tcp_pose(self.model, self.data)

    def solve(self, qpos: np.ndarray, position: np.ndarray, yaw: float = 0.0, rotation: np.ndarray | None = None,
              q_start: np.ndarray | None = None, orientation_cost: float | None = None,
              max_iter: int = 100) -> tuple[np.ndarray, float, float]:
        """Inverse kinematics: joint angles that bring the gripper to `position` with rotation `rotation` (default:
        pointing down at `yaw`). qpos: the full current sim.data.qpos (only the arm's entries change, on the private
        copy); q_start: initial guess for the six joints (default: their current value); orientation_cost: for this
        call only (default: the constructor's). Returns (q, position_error_m, rotation_error_rad), both of the TCP."""
        position = np.asarray(position, float)
        R_goal = top_down_orientation(yaw) if rotation is None else rotation
        quat_goal = quat_from_mat(R_goal)
        w_rot = self.orientation_cost if orientation_cost is None else orientation_cost
        self.data.qpos[:] = qpos
        x0 = np.clip(np.array(qpos, float)[self.qadr] if q_start is None else np.asarray(q_start, float),
                     *self.bounds)
        x, _ = minimize.least_squares(
            x0, lambda x: self._residual(x, position, quat_goal, w_rot), bounds=self.bounds,
            jacobian=lambda x, r: self._jacobian(x, position, quat_goal, w_rot),
            max_iter=max_iter, verbose=0, output=io.StringIO())
        p, R = self.forward(x)
        return x.copy(), float(np.linalg.norm(p - position)), rotation_angle(R_goal, R)

    def _residual(self, x: np.ndarray, position: np.ndarray, quat_goal: np.ndarray, w_rot: float) -> np.ndarray:
        """x: (6, k) joint angles, one column per point (minimize evaluates several at once). Returns (15, k)."""
        out = []
        for q in x.T:
            p, R = self.forward(q)
            rot = np.empty(3)
            mujoco.mju_subQuat(rot, quat_from_mat(R), quat_goal)    # rotation from the goal to the current one
            out.append(np.concatenate([p - position, w_rot * rot, self.posture_cost * (q - HOME)]))
        return np.stack(out, axis=1)

    def _jacobian(self, x: np.ndarray, position: np.ndarray, quat_goal: np.ndarray, w_rot: float) -> np.ndarray:
        """Analytic Jacobian (15, 6) of the residual at one point x (6, 1)."""
        p, R = self.forward(x[:, 0])
        mujoco.mj_comPos(self.model, self.data)
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jac(self.model, self.data, jp, jr, p, self.body)          # at the TCP point, on link6
        D = np.empty((3, 3))
        mujoco.mjd_subQuat(quat_from_mat(R), quat_goal, D, None)             # d rot / d (local rotation of link6)
        j_rot = w_rot * D @ R.T @ jr[:, self.dadr]                           # world angular velocity -> local
        return np.vstack([jp[:, self.dadr], j_rot, self.posture_cost * np.eye(6)])
