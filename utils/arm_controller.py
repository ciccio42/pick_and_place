import numpy as np

from utils.kinematics import Kinematics
from utils.kinematics_utils import (ARM_JOINTS, GRIPPER_CLOSED, GRIPPER_OPEN, move_joints, set_gripper, tcp_pose,
                                    tilt)


class ArmController():
    """Moves the arm and the gripper of a scene: computes joint angles with Kinematics and sends them to the position
    actuators through sim.data.ctrl, advancing the time with sim.step (every motion uses the scene's time).

    Pick and place is made of four blocking primitives, called in this order for every object:
        1. move_towards(target)              above the target object, gripper open
        2. pre_grasp_and_pick(target, z)     down to the grasp height with the gripper vertical, close
        3. lift_up()                         straight up, to the travel height
        4. place(bin, z)                     above the bin, down to the release height, open, up again
    """

    TRAVEL_Z = 0.20                 # m, TCP height for the moves above the table
    GRASP_ORIENTATION_COST = 0.5    # vertical gripper close to the object (see Kinematics)
    EMPTY_GRASP = 0.004             # m, finger opening below which nothing is held

    def __init__(self, sim, kinematics: Kinematics = None):
        """sim: the scene. kinematics: the inverse kinematics to use (default: Kinematics(sim.model))."""
        self.sim = sim
        self.kinematics = kinematics if kinematics is not None else Kinematics(sim.model)
        self.qadr = [sim.model.joint(j).qposadr[0] for j in ARM_JOINTS]

    # ------------------------------------------------------------ state
    @property
    def q(self) -> np.ndarray:
        """Current angles of the six arm joints (rad)."""
        return self.sim.data.qpos[self.qadr].copy()

    def tcp(self):
        """Current gripper pose: (TCP position, link6 rotation), base frame."""
        return tcp_pose(self.sim.model, self.sim.data)

    def gripper_opening(self) -> float:
        """Current distance between the fingers (m), 0 .. 0.07."""
        return 2 * float(self.sim.data.qpos[self.sim.model.joint("joint7").qposadr[0]])

    def holding(self) -> bool:
        """True if the closed fingers are stopped by something, i.e. an object is between them."""
        return self.gripper_opening() > self.EMPTY_GRASP

    # ------------------------------------------------------------ the four primitives
    def move_towards(self, target, travel_z=None) -> bool:
        """Phase 1: opens the gripper and brings it above `target` (x, y from it) at the travel height.
        Returns False if that pose is out of reach."""
        self.open_gripper()
        return self.reach([target[0], target[1], self.TRAVEL_Z if travel_z is None else travel_z])

    def pre_grasp_and_pick(self, target, grasp_z) -> bool:
        """Phase 2: down to grasp_z above `target` with the gripper vertical (where reachable), then closes.
        Returns True if an object is between the fingers."""
        self.reach([target[0], target[1], grasp_z], orientation_cost=self.GRASP_ORIENTATION_COST)
        self.close_gripper()
        return self.holding()

    def lift_up(self, travel_z=None) -> bool:
        """Phase 3: straight up from where the gripper is, to the travel height."""
        p, _ = self.tcp()
        return self.reach([p[0], p[1], self.TRAVEL_Z if travel_z is None else travel_z])

    def place(self, bin_position, release_z, travel_z=None) -> bool:
        """Phase 4: above the bin at the travel height, down to release_z, opens the gripper, back up.
        Returns False if the bin is out of reach (the object is then still in the gripper)."""
        travel_z = self.TRAVEL_Z if travel_z is None else travel_z
        if not self.reach([bin_position[0], bin_position[1], travel_z]):
            return False
        self.reach([bin_position[0], bin_position[1], release_z])
        self.open_gripper()
        self.reach([bin_position[0], bin_position[1], travel_z])
        return True

    # ------------------------------------------------------------ building blocks
    def move_to(self, target_position, yaw=None, orientation_cost=None, duration=1.0, max_error=0.005):
        """Moves the gripper (TCP) to target_position, pointing down. yaw: direction of the gripper's x axis in the
        horizontal plane (default: from the base towards the target); orientation_cost: see Kinematics (low: exact
        position, the gripper may tilt; high, e.g. 0.5: vertical gripper). The arm does not move if the IK cannot
        bring the TCP within max_error m of the target. Returns True if it moved."""
        target_position = np.asarray(target_position, float)
        if yaw is None:
            yaw = float(np.arctan2(target_position[1], target_position[0]))
        q, pos_err, _ = self.kinematics.solve(self.sim.data.qpos, target_position, yaw=yaw,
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
