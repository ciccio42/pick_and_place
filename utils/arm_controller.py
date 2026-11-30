import numpy as np

from utils.kinematics import Kinematics
from utils.kinematics_utils import (ARM_JOINTS, GRIPPER_CLOSED, GRIPPER_OPEN, move_joints, set_gripper, tcp_pose,
                                    tilt)


class ArmController():
    """Moves the arm and the gripper of a scene: computes joint angles with Kinematics and sends them to the position
    actuators through sim.data.ctrl, advancing the time with sim.step (every motion uses the scene's time)."""

    def __init__(self, sim, kinematics: Kinematics = None):
        """sim: the scene. kinematics: the inverse kinematics to use (default: Kinematics(sim.model))."""
        self.sim = sim
        self.kinematics = kinematics if kinematics is not None else Kinematics(sim.model)
        self.qadr = [sim.model.joint(j).qposadr[0] for j in ARM_JOINTS]

    @property
    def q(self) -> np.ndarray:
        """Current angles of the six arm joints (rad)."""
        return self.sim.data.qpos[self.qadr].copy()

    def tcp(self):
        """Current gripper pose: (TCP position, link6 rotation), base frame."""
        return tcp_pose(self.sim.model, self.sim.data)

    def move_to(self, target_position, yaw=None, orientation_cost=None, duration=1.0, max_error=0.005):
        """Moves the gripper (TCP) to target_position, pointing down. yaw: direction of the gripper's x axis in the
        horizontal plane (default: from the base towards the target); orientation_cost: see Kinematics (low: exact
        position, the gripper may tilt; high, e.g. 0.5: vertical gripper). The arm does not move if the IK cannot
        bring the TCP within max_error m of the target. Returns True if it moved."""
        target_position = np.asarray(target_position, float)
        if yaw is None:
            yaw = float(np.arctan2(target_position[1], target_position[0]))
        q, pos_err, rot_err = self.kinematics.solve(self.sim.data.qpos, target_position, yaw=yaw,
                                                    orientation_cost=orientation_cost)
        if pos_err > max_error:
            print(f"move_to {target_position.round(3)}: out of reach (IK error {1000 * pos_err:.1f} mm), not moving")
            return False
        move_joints(self.sim, q, duration=duration)
        return True

    def reach(self, target_position, **kwargs):
        """Moves the gripper to target_position (see move_to for the options)."""
        p, R = self.tcp()
        print(f"Reaching to position: {np.round(target_position, 3)} from {p.round(3)} (tilt {np.degrees(tilt(R)):.0f} deg)")
        return self.move_to(target_position, **kwargs)

    def open_gripper(self, wait=0.4):
        set_gripper(self.sim, GRIPPER_OPEN, wait)

    def close_gripper(self, wait=0.6):
        set_gripper(self.sim, GRIPPER_CLOSED, wait)
