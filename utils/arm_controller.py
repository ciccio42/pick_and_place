from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from utils.kinematics import Kinematics
from utils.kinematics_utils import (ARM_JOINTS, GRIPPER_CLOSED, GRIPPER_OPEN, HOME, move_joints, set_gripper, tcp_pose,
                                    tilt)

if TYPE_CHECKING:                   # only for the type hints: importing env sets MUJOCO_GL
    from env import Sim


class ArmController():
    """Moves the arm and the gripper of a scene: computes joint angles with Kinematics and sends them to the position
    actuators through sim.data.ctrl, advancing the time with sim.step (every motion uses the scene's time).

    Pick and place is made of blocking primitives. Each takes the target pose of the gripper (TCP) in the base frame:
    position, a 3-vector (m), and orientation, a 3x3 rotation matrix (columns: the gripper's x, y, z axes; z is the
    approach axis, the fingers close along y). kinematics_utils.down_rotation(yaw) gives a gripper pointing down.
        1. move_towards(position, orientation)   gripper open, to the pose above the object
        2. pre_grasp(position, orientation)      to the grasp pose, near the object (then close_gripper, holding)
        3. lift_up(position, orientation)        to the pose above the table, with the object
        4. place(position, orientation)          above the release pose, down to it, open, back up
    """

    TRAVEL_Z = 0.20                 # m, TCP height for the moves above the table
    GRASP_ORIENTATION_COST = 0.5    # vertical gripper close to the object (see Kinematics)
    EMPTY_GRASP = 0.004             # m, finger opening below which nothing is held
    STEP_BY_STEP = False            # debug: wait for Enter before every motion of the arm and of the gripper

    def _pause(self, what: str) -> None:
        """Debug (STEP_BY_STEP): waits for Enter before a motion; typing c and Enter continues without pauses."""
        if self.STEP_BY_STEP and input(f"[{self.sim.time:6.2f} s] next: {what} -- Enter (c: continue) ").strip() == "c":
            ArmController.STEP_BY_STEP = False

    def __init__(self, sim: Sim, kinematics: Kinematics | None = None) -> None:
        """sim: the scene. kinematics: the inverse kinematics to use (default: Kinematics(sim.model))."""
        self.sim = sim
        self.kinematics = kinematics if kinematics is not None else Kinematics(sim.model)
        self.qadr = [sim.model.joint(j).qposadr[0] for j in ARM_JOINTS]

    # ------------------------------------------------------------ state
    @property
    def q(self) -> np.ndarray:
        """Current angles of the six arm joints (rad)."""
        return self.sim.data.qpos[self.qadr].copy()

    def tcp(self) -> tuple[np.ndarray, np.ndarray]:
        """Current gripper pose: (TCP position, link6 rotation), base frame."""
        return tcp_pose(self.sim.model, self.sim.data)

    def gripper_opening(self) -> float:
        """Current distance between the fingers (m), 0 .. 0.07."""
        return 2 * float(self.sim.data.qpos[self.sim.model.joint("joint7").qposadr[0]])

    def holding(self) -> bool:
        """True if the closed fingers are stopped by something, i.e. an object is between them."""
        return self.gripper_opening() > self.EMPTY_GRASP

    # ------------------------------------------------------------ the primitives
    def move_towards(self, position: np.ndarray, orientation: np.ndarray) -> bool:
        """Phase 1: opens the gripper and brings it to `position` with `orientation` (e.g. above the target object).
        Returns False if that pose is out of reach."""
        self.open_gripper()
        return self.reach(position, orientation)

    def pre_grasp(self, depth_image: np.ndarray) -> bool:
        pass
        

    def lift_up(self, position: np.ndarray, orientation: np.ndarray) -> bool:
        """Phase 3: brings the gripper, with the object, to `position` with `orientation` (e.g. straight above the
        grasp pose). Returns False if that pose is out of reach."""
        return self.reach(position, orientation)

    def place(self, position: np.ndarray, orientation: np.ndarray, travel_z: float | None = None) -> bool:
        """Phase 4: to travel_z above `position` (default TRAVEL_Z), down to `position` (the release pose), opens the
        gripper, back up; `orientation` throughout. Returns False if the pose above is out of reach (the object is
        then still in the gripper)."""
        above = np.array([position[0], position[1], self.TRAVEL_Z if travel_z is None else travel_z])
        if not self.reach(above, orientation):
            return False
        self.reach(position, orientation)
        self.open_gripper()
        self.reach(above, orientation)
        return True

    # ------------------------------------------------------------ building blocks
    def move_to(self, position: np.ndarray, orientation: np.ndarray, orientation_cost: float | None = None,
                duration: float = 1.0, max_error: float = 0.005) -> bool:
        """Moves the gripper (TCP) to `position` (m) with `orientation` (3x3 rotation matrix), both in the base frame.
        orientation_cost: see Kinematics (low: exact position, the gripper may tilt where the orientation is out of
        reach; high, e.g. 0.5: the orientation is kept). The arm does not move if the IK cannot bring the TCP within
        max_error m of `position`. Returns True if it moved.

        The two fingers are symmetric, so `orientation` and the same one turned by 180 deg about the approach axis
        give the same grasp; and the IK, started from the current angles, can land on a "flipped" wrist (joints 4
        and 5 turned by ~100 deg, near the base). So four solutions are computed, both orientations started from the
        current angles and from HOME, and among those that reach the target the one that moves the wrist (joints 4-6)
        least is used: the gripper does not spin needlessly."""
        position = np.asarray(position, float)
        orientation = np.asarray(orientation, float)
        flipped = orientation @ np.diag([-1.0, -1.0, 1.0])         # 180 deg about the gripper's own z axis
        q0 = self.q
        candidates = [self.kinematics.solve(self.sim.data.qpos, position, rotation=R, q_start=start,
                                            orientation_cost=orientation_cost)
                      for R in (orientation, flipped) for start in (q0, HOME)]
        reachable = [c for c in candidates if c[1] <= max_error] or candidates
        q, pos_err, _ = min(reachable, key=lambda c: np.abs(c[0][3:] - q0[3:]).max())
        if pos_err > max_error:
            print(f"move_to {position.round(3)}: out of reach (IK error {1000 * pos_err:.1f} mm), not moving")
            return False
        self._pause(f"move the gripper to {position.round(3)}")
        move_joints(self.sim, q, duration=duration)
        return True

    def reach(self, position: np.ndarray, orientation: np.ndarray, **kwargs) -> bool:
        """Moves the gripper to `position` with `orientation` (see move_to for the options)."""
        p, R = self.tcp()
        print(f"Reaching to position: {np.round(position, 3)} from {p.round(3)} (tilt {np.degrees(tilt(R)):.0f} deg)")
        return self.move_to(position, orientation, **kwargs)

    def open_gripper(self, wait: float = 0.4) -> None:
        self._pause("open the gripper")
        set_gripper(self.sim, GRIPPER_OPEN, wait)

    def close_gripper(self, wait: float = 0.6) -> None:
        self._pause("close the gripper")
        set_gripper(self.sim, GRIPPER_CLOSED, wait)
