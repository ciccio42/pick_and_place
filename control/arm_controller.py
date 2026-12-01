"""Arm and gripper control: the pick-and-place motion primitives (ArmController) on top of the inverse kinematics."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from control.kinematics import Kinematics
from control.kinematics_utils import (ARM_JOINTS, GRIPPER_CLOSED, GRIPPER_OPEN, HOME, move_joints, move_through,
                                    set_gripper, tcp_pose, tilt)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:                   # only for the type hints: importing env sets MUJOCO_GL
    from env import Sim


class ArmController():
    """Moves the arm and the gripper of a scene: computes joint angles with Kinematics and sends them to the position
    actuators through sim.data.ctrl, advancing the time with sim.step (every motion uses the scene's time).

    Pick and place is made of blocking primitives. Each takes the target pose of the gripper (TCP) in the base frame:
    position, a 3-vector (m), and orientation, a 3x3 rotation matrix (columns: the gripper's x, y, z axes; z is the
    approach axis, the fingers close along y). kinematics_utils.top_down_orientation(yaw) gives a gripper pointing down.
        1. move_towards(position, orientation)   gripper open, to the pose above the object
        2. pre_grasp(position, orientation)      to the grasp pose, near the object (then close_gripper, holding)
        3. lift_up(position, orientation)        to the pose above the table, with the object
        4. place(position, orientation)          above the release pose, down to it, open, back up
    """

    TRAVEL_Z = 0.20                 # m, TCP height for the moves above the table
    GRASP_ORIENTATION_COST = 0.5    # vertical gripper close to the object (see Kinematics)
    ORIENTATION_MARGIN = np.radians(2.0)    # move_to: IK solutions this close to the best orientation are equivalent
    PATH_STEP = 0.01                # m, distance between the IK points of a straight motion (move_straight)
    STRAIGHT_SPEED = 0.10           # m/s, TCP speed along a straight motion
    MIN_STRAIGHT_DURATION = 0.5     # s
    # The fingers along the approach axis, from the TCP (model: link7/link8 contact boxes from 75 to 135 mm in link6's
    # frame, gripper body's collision capsule up to 59.7 mm, TCP at 120 mm): contact pads 6 cm long.
    FINGER_CONTACT_ABOVE_TCP = 0.045    # m, upper end of the pads above the TCP (the body ends ~0.06 above it)
    FINGERTIP_BELOW_TCP = 0.015         # m, fingertips below the TCP: the lowest TCP height above the table
    BODY_ABOVE_TCP = 0.06               # m, the gripper's body (collision capsule) starts this far above the TCP
    FINGER_HALF_SPAN = 0.040            # m, open fingers' pads reach this far from the TCP across the fingers (+-15 mm
                                        # along)
    EMPTY_GRASP = 0.004             # m, finger opening below which nothing is held
    LIFT_STEP = 0.02                # m, lift_up: lower the target by this much while it is out of reach
    ALLOW_FLIP = True               # the IK may use the orientation turned by 180 deg about the gripper's axis
                                    # (same grasp, the fingers are symmetric); False: exactly the one requested,
                                    # e.g. to keep the wrist camera on a given side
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

    def pre_grasp(self, position: np.ndarray, orientation: np.ndarray, table_z: float) -> bool:
        """Phase 2: brings the gripper down around the object, ready to close.
        position: the grasp point, i.e. the centre of the object's top (x, y, z_top), e.g. from
        WristCamera.localize_grasp_point; orientation: the gripper's rotation; table_z: the table's height (m).

        The TCP goes to x, y and to grasp_z = max(z_top - FINGER_CONTACT_ABOVE_TCP, table_z + FINGERTIP_BELOW_TCP):
        the object's top reaches the upper end of the fingers' contact pads, so the whole 6 cm of pads hold the
        object while the gripper's body (which ends 60 mm above the TCP) stays 15 mm above the top; for an object lower
        than that, the fingertips stop just above the table.
        Two straight motions (move_straight): first horizontally, at the current height, to the vertical over the
        grasp point (and to `orientation`); then straight down to grasp_z. All along, the gripper is as vertical as
        the arm allows (GRASP_ORIENTATION_COST; a slight tilt only where vertical is out of reach, i.e. with the TCP
        above ~0.13 m, as joint5 stops at +-70 deg), so the fingers come down parallel to the object's sides instead
        of sweeping in from one side. Returns False if a motion is out of reach."""
        grasp_z = max(position[2] - self.FINGER_CONTACT_ABOVE_TCP, table_z + self.FINGERTIP_BELOW_TCP)
        p, R = self.tcp()
        above = np.array([position[0], position[1], p[2]])
        target = np.array([position[0], position[1], grasp_z])
        logger.debug(f"pre-grasp: over {above.round(3)}, then straight down to {target.round(3)} "
                     f"(tilt now {np.degrees(tilt(R)):.0f} deg)")
        return (self.move_straight(above, orientation, orientation_cost=self.GRASP_ORIENTATION_COST)
                and self.move_straight(target, orientation, orientation_cost=self.GRASP_ORIENTATION_COST))

    def grasp_object(self, wait: float = 0.6) -> bool:
        """Phase 2, end: closes the fingers on the object, after pre_grasp, and lets them settle for `wait` s.
        Returns True if the object has been picked, i.e. the fingers stopped on something: their opening is still
        above EMPTY_GRASP (closing on nothing brings them to 0). It does not lift the object: whether it stays in the
        gripper shows only while lifting (lift_up, then holding())."""
        self.close_gripper(wait)
        picked = self.holding()
        logger.info(f"grasp: fingers {1000 * self.gripper_opening():.1f} mm apart -> "
                    f"{'object picked' if picked else 'nothing between the fingers'}")
        return picked


    def lift_up(self, position: np.ndarray, orientation: np.ndarray, min_z: float | None = None) -> bool:
        """Phase 3: brings the gripper, with the object, to `position` with `orientation` (e.g. straight above the
        grasp pose) along a straight line (move_straight), so that the object is not dragged sideways into its
        neighbours as a joint-space motion could. If `position` is out of reach, lower heights are tried, LIFT_STEP
        at a time, down to min_z (default: TRAVEL_Z, or `position`'s height if lower).
        Returns False if no height is reachable, or if the object is no longer between the fingers at the top."""
        position = np.asarray(position, float)
        min_z = min(self.TRAVEL_Z if min_z is None else min_z, position[2])
        p, R = self.tcp()
        logger.debug(f"Lift up: straight to {position.round(3)} from {p.round(3)} (tilt {np.degrees(tilt(R)):.0f} deg)")
        for z in np.arange(position[2], min_z - 1e-9, -self.LIFT_STEP).tolist() + [min_z]:
            # the out-of-reach attempts are expected (logged at DEBUG level)
            reached = self.move_straight(np.array([position[0], position[1], z]), orientation)
            if reached:
                return self.holding()
        logger.debug(f"lift up: out of reach down to z {min_z:.3f}")
        return False

    def place(self, position: np.ndarray, orientation: np.ndarray, min_z: float | None = None) -> bool:
        """Phase 4: puts the held object down at `position`, the release pose of the TCP (e.g. above the container's
        floor), avoiding the objects on the way and in the container:
            1. carry: a straight horizontal line, at the current (lifted) height, to the vertical over `position`;
               the object's bottom stays above the other objects, while a joint-space motion could dip on the way.
               If a point of that line is out of reach, lower heights are tried (LIFT_STEP at a time, down to min_z,
               default TRAVEL_Z), and as a last resort a joint-space motion at TRAVEL_Z;
            2. straight down to `position`, the gripper as vertical as the arm allows (GRASP_ORIENTATION_COST: a
               tilted gripper swings a long held object into the container's walls); 3. open the gripper; 4. straight up
               again to the carrying height, so that
               the fingers leave the container without touching what is in it.
        `orientation` is kept throughout. Returns False if the container could not be reached (the object is then still
        in the gripper)."""
        position = np.asarray(position, float)
        start, _ = self.tcp()
        min_z = min(self.TRAVEL_Z if min_z is None else min_z, start[2])
        logger.debug(f"place: carry at z {start[2]:.3f} to over {position[:2].round(3)}, "
                     f"then down to z {position[2]:.3f}")
        carried = False
        for z in np.arange(start[2], min_z - 1e-9, -self.LIFT_STEP).tolist() + [min_z]:
            # the out-of-reach attempts are expected (logged at DEBUG level)
            carried = self.move_straight(np.array([position[0], position[1], z]), orientation)
            if carried:
                break
        if not carried and not self.reach([position[0], position[1], self.TRAVEL_Z], orientation):
            return False
        carry_z = self.tcp()[0][2]
        if not self.move_straight(position, orientation, orientation_cost=self.GRASP_ORIENTATION_COST):
            logger.warning("place: the release pose is out of reach, releasing from here")
        self.open_gripper()
        self.move_straight(np.array([position[0], position[1], carry_z]), orientation)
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
        current angles and from HOME. Among those that reach the target, the ones closest to the requested orientation
        (within ORIENTATION_MARGIN of the best) are kept, and of these the one that moves the wrist (joints 4-6)
        least is used: the gripper keeps the orientation where it can, and does not spin needlessly."""
        position = np.asarray(position, float)
        q, pos_err, _, _ = self._best_solution(position, np.asarray(orientation, float), orientation_cost, max_error)
        if pos_err > max_error:
            logger.debug(f"move_to {position.round(3)}: out of reach (IK error {1000 * pos_err:.1f} mm), not moving")
            return False
        self._pause(f"move the gripper to {position.round(3)}")
        move_joints(self.sim, q, duration=duration)
        return True

    def _best_solution(self, position: np.ndarray, orientation: np.ndarray, orientation_cost: float | None,
                       max_error: float) -> tuple[np.ndarray, float, float, np.ndarray]:
        """The IK solution move_to uses (see its docstring): both finger orientations, from the current angles and
        from HOME; the reachable ones closest to the orientation, then the least wrist motion.
        Returns (q, position error, rotation error, the orientation it reaches: `orientation` or its flip)."""
        flipped = orientation @ np.diag([-1.0, -1.0, 1.0])         # 180 deg about the gripper's own z axis
        q0 = self.q
        orientations = (orientation, flipped) if self.ALLOW_FLIP else (orientation,)
        candidates = [(*self.kinematics.solve(self.sim.data.qpos, position, rotation=R, q_start=start,
                                              orientation_cost=orientation_cost), R)
                      for R in orientations for start in (q0, HOME)]
        reachable = [c for c in candidates if c[1] <= max_error] or candidates
        best_rot = min(c[2] for c in reachable)
        oriented = [c for c in reachable if c[2] <= best_rot + self.ORIENTATION_MARGIN]
        return min(oriented, key=lambda c: np.abs(c[0][3:] - q0[3:]).max())

    def move_straight(self, position: np.ndarray, orientation: np.ndarray, orientation_cost: float | None = None,
                      max_error: float = 0.005, duration: float | None = None) -> bool:
        """Moves the TCP along the straight segment from where it is to `position`, ending with `orientation`.
        The end pose is solved first, as move_to does (the best orientation and wrist configuration). The segment is
        cut every PATH_STEP m and solved backwards, from the end towards the start, each point's IK starting from the
        solution of the point after it: the whole motion keeps the end's configuration, so near the end (e.g. at the
        object) the gripper has the requested orientation, and any change of orientation happens near the start.
        Every point asks for `orientation` with orientation_cost; where that leaves the TCP more than max_error off
        the line, it is solved again with the default (low) cost, i.e. the gripper may tilt there. The arm then goes
        through all the points in one smooth motion at about STRAIGHT_SPEED. Nothing moves, and it returns False,
        if a point is out of reach. duration: of the motion (s), e.g. to move along with something; default: the
        length at STRAIGHT_SPEED, at least MIN_STRAIGHT_DURATION."""
        position = np.asarray(position, float)
        start, _ = self.tcp()
        length = float(np.linalg.norm(position - start))
        q_end, err, _, R = self._best_solution(position, np.asarray(orientation, float), orientation_cost, max_error)
        if err > max_error and orientation_cost is not None:       # the orientation is out of reach here: let it tilt
            q_end, err, _, R = self._best_solution(position, np.asarray(orientation, float), None, max_error)
        if err > max_error:
            logger.debug(f"move_straight to {position.round(3)}: out of reach (IK error {1000 * err:.1f} mm)")
            return False
        qpos, backwards = self.sim.data.qpos.copy(), [q_end]
        n = max(1, int(np.ceil(length / self.PATH_STEP)))
        for k in range(n - 1, 0, -1):
            p = start + (position - start) * k / n
            q, err, _ = self.kinematics.solve(qpos, p, rotation=R, q_start=backwards[-1],
                                              orientation_cost=orientation_cost)
            if err > max_error and orientation_cost is not None:
                q, err, _ = self.kinematics.solve(qpos, p, rotation=R, q_start=backwards[-1])
            if err > max_error:
                logger.debug(f"move_straight to {position.round(3)}: {p.round(3)} out of reach "
                             f"(IK error {1000 * err:.1f} mm)")
                return False
            backwards.append(q)
        waypoints = [self.q] + backwards[::-1]
        self._pause(f"move the gripper in a straight line to {position.round(3)}")
        if duration is None:
            duration = max(self.MIN_STRAIGHT_DURATION, length / self.STRAIGHT_SPEED)
        move_through(self.sim, waypoints, duration=duration)
        return True

    def reach(self, position: np.ndarray, orientation: np.ndarray, **kwargs) -> bool:
        """Moves the gripper to `position` with `orientation` (see move_to for the options)."""
        p, R = self.tcp()
        logger.debug(f"reach: to {np.round(position, 3)} from {p.round(3)} (tilt {np.degrees(tilt(R)):.0f} deg)")
        return self.move_to(position, orientation, **kwargs)

    def open_gripper(self, wait: float = 0.4) -> None:
        """Opens the gripper fully and lets the fingers move for `wait` s."""
        self._pause("open the gripper")
        set_gripper(self.sim, GRIPPER_OPEN, wait)

    def close_gripper(self, wait: float = 0.6) -> None:
        """Closes the gripper (position control: the fingers stop on an object) and lets them settle for `wait` s."""
        self._pause("close the gripper")
        set_gripper(self.sim, GRIPPER_CLOSED, wait)
