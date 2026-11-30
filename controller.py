import numpy as np

from utils.perception import Perception
from utils.perception_utils import camera_pose, draw_blobs, save_debug_images
from utils.arm_controller import ArmController
from utils.kinematics import Kinematics


class Controller():
    TRAVEL_Z = 0.20                 # m, TCP height for the moves between object and bin
    MIN_GRASP_ABOVE_BIN = 0.015     # m, lowest grasp height above the bin's centre height (about the table)
    RELEASE_ABOVE_BIN = 0.06        # m, held object's bottom above the bin's centre height when released
    GRASP_ORIENTATION_COST = 0.5    # vertical gripper close to the object (see Kinematics)

    def __init__(self, sim, debug_dir=None):
        """debug_dir: if given, the camera images are saved there; None (default) saves nothing."""
        self.sim = sim
        self.step_count = 0
        self.debug_dir = debug_dir
        self.done = False

        # create a perception module instance
        self.perception_wrist = Perception(K_depth=sim.intrinsics("depth"),
                                           K_color=sim.intrinsics("color"),
                                           debug_dir=debug_dir)
        self.perception_head = Perception(K_depth=sim.intrinsics("depth"),
                                          K_color=sim.intrinsics("color"),
                                          debug_dir=debug_dir)
        self.controller = ArmController(sim, Kinematics(sim.model))

    def localize(self):
        """Finds the bin and the objects in the head camera's images. Returns (bin blob, list of object blobs);
        each blob's "xyz" is its position in the base frame (see Perception.get_object_positions)."""
        color_image = self.sim.color(camera="head")
        depth_image = self.sim.depth(camera="head")
        result = self.perception_head.get_object_positions(color_image, depth_image, camera_pose(self.sim, "head"))

        if self.debug_dir is not None:
            save_debug_images(self.debug_dir, "head", color_image, depth_image)
            save_debug_images(self.debug_dir, "head_blobs", draw_blobs(color_image, result))
        b = result["bin"]
        print(f"bin at {None if b is None else b['xyz'].round(3)};\n {len(result['objects'])} objects:")
        for o in result["objects"]:
            print(f"   at {None if o['xyz'] is None else o['xyz'].round(3)}, hue {o['hue']:.2f}, {o['area']} px")
        return result["bin"], result["objects"]

    def step(self):
        """Handles one object per call, blocking: every motion advances the time until it is over.
        The first call localizes the bin and the objects. Returns False when there is nothing left to do."""
        if self.step_count == 0:
            # first step: localize the bin and the objects
            self.bin, self.objects = self.localize()
            # nearest to the base first; objects without a 3D position cannot be reached
            self.objects = sorted((o for o in self.objects if o["xyz"] is not None),
                                  key=lambda o: np.hypot(*o["xyz"][:2]))
        self.step_count += 1

        if self.bin is None or self.bin["xyz"] is None or not self.objects:
            self.done = True
            return False
        self.pick_and_place(self.objects.pop(0))
        return True

    def pick_and_place(self, obj):
        """The whole sequence for one object, blocking."""
        x, y, z = obj["xyz"]
        bx, by, bz = self.bin["xyz"]
        grasp_z = max(z, bz + self.MIN_GRASP_ABOVE_BIN)     # not below the table (the bin's floor is about there)
        arm = self.controller

        # 1. Reach: above the object, gripper open
        arm.open_gripper()
        if not arm.reach([x, y, self.TRAVEL_Z]):
            return False
        # 2. Grasp: down with the gripper vertical, close
        arm.reach([x, y, grasp_z], orientation_cost=self.GRASP_ORIENTATION_COST)
        arm.close_gripper()
        # 3. Lift
        arm.reach([x, y, self.TRAVEL_Z])
        # 4. Move to bin
        arm.reach([bx, by, self.TRAVEL_Z])
        arm.reach([bx, by, bz + self.RELEASE_ABOVE_BIN + (grasp_z - bz)])
        # 5. Release, then up again
        arm.open_gripper()
        arm.reach([bx, by, self.TRAVEL_Z])
        return True
