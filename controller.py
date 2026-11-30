import numpy as np

from utils.perception import Perception
from utils.perception_utils import camera_pose, draw_blobs, save_debug_images
from utils.arm_controller import ArmController
from utils.kinematics import Kinematics


class Controller():
    MIN_GRASP_ABOVE_BIN = 0.015     # m, lowest grasp height above the bin's centre height (about the table)
    RELEASE_ABOVE_BIN = 0.06        # m, held object's bottom above the bin's centre height when released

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
            # nearest to the bin first: the later, farther objects are carried over the ground the earlier ones
            # have left free. Objects without a 3D position cannot be reached.
            if self.bin is not None and self.bin["xyz"] is not None:
                self.objects = sorted((o for o in self.objects if o["xyz"] is not None),
                                      key=lambda o: np.hypot(*(o["xyz"][:2] - self.bin["xyz"][:2])))
        self.step_count += 1

        if self.bin is None or self.bin["xyz"] is None or not self.objects:
            self.done = True
            return False
        self.pick_and_place(self.objects.pop(0))
        return True

    def pick_and_place(self, obj):
        """The four phases for one object, blocking. Returns True if the object was released over the bin."""
        x, y, z = obj["xyz"]
        bx, by, bz = self.bin["xyz"]
        grasp_z = max(z, bz + self.MIN_GRASP_ABOVE_BIN)     # not below the table (the bin's floor is about there)
        release_z = bz + self.RELEASE_ABOVE_BIN + (grasp_z - bz)
        arm = self.controller

        # Phase 1 - Move towards the target object
        if not arm.move_towards(obj["xyz"]):
            return False
        # Phase 2 - Pre-grasp and pick
        held = arm.pre_grasp_and_pick(obj["xyz"], grasp_z)
        # Phase 3 - Lift up (also when the grasp missed: the gripper must leave the object's surroundings)
        arm.lift_up()
        if not held:
            print("   nothing in the gripper")
            return False
        # Phase 4 - Place
        return arm.place(self.bin["xyz"], release_z)
