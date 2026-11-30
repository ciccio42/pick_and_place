from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from utils.perception import HeadPerception, WristPerception
from utils.arm_controller import ArmController
from utils.kinematics import Kinematics
from utils.kinematics_utils import down_rotation
from env.sim import MIN_RANGE, MAX_RANGE, BASELINE

if TYPE_CHECKING:                   # only for the type hints: importing env sets MUJOCO_GL
    from env import Sim


class Controller():
    MIN_GRASP_ABOVE_BIN = 0.015     # m, lowest grasp height above the bin's centre height (about the table)
    RELEASE_ABOVE_BIN = 0.06        # m, held object's bottom above the bin's centre height when released
    DEBUG_DIR: str | None = None    # debug: where to save the camera images when no debug_dir is passed (main.py)
    

    def __init__(self, sim: Sim, debug_dir: str | None = None) -> None:
        """debug_dir: if given, the camera images the perception uses are saved there; None (default): DEBUG_DIR,
        which main.py sets with --save-images; if that is None too, nothing is saved."""
        debug_dir = debug_dir if debug_dir is not None else self.DEBUG_DIR
        self.sim = sim
        self.step_count = 0
        self.debug_dir = debug_dir
        self.done = False

        # perception: the head camera for the objects and the bin, the wrist camera for the grasp point
        self.head_perception = HeadPerception(sim, debug_dir=debug_dir)
        self.wrist_perception = WristPerception(sim, debug_dir=debug_dir)
        self.controller = ArmController(sim, Kinematics(sim.model))

    def localize(self) -> tuple[dict | None, list[dict]]:
        """Finds the bin and the objects in the head camera's images. Returns (bin blob, list of object blobs);
        each blob's "xyz" is its position in the base frame (see HeadPerception.localize_objects)."""
        result = self.head_perception.localize_objects()
        b = result["bin"]
        print(f"bin at {None if b is None else b['xyz'].round(3)};\n {len(result['objects'])} objects:")
        for o in result["objects"]:
            print(f"   at {None if o['xyz'] is None else o['xyz'].round(3)}, hue {o['hue']:.2f}, {o['area']} px")
        return result["bin"], result["objects"]

    def step(self) -> bool:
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

    def pick_and_place(self, obj: dict) -> bool:
        """The four phases for one object, blocking. Returns True if the object was released over the bin."""
        x, y, z = obj["xyz"]
        bx, by, bz = self.bin["xyz"]
        grasp_z = max(z, bz + self.MIN_GRASP_ABOVE_BIN)     # not below the table (the bin's floor is about there)
        release_z = bz + self.RELEASE_ABOVE_BIN + (grasp_z - bz)
        arm = self.controller
        # gripper pointing down, its x axis along the line base -> object (fingers closing across it); same for the bin
        grasp_R = down_rotation(np.arctan2(y, x))
        bin_R = down_rotation(np.arctan2(by, bx))

        # Phase 1 - Move towards the target object
        if not arm.move_towards([x, y, z+MIN_RANGE], grasp_R):
            return False
        
        # Phase 2 - Pre-grasp
        result = self.wrist_perception.localize_grasp_point(obj)
        
        # Phase 2.1 - Move towards the grasp point
        table_z = result["table_z"] if result["table_z"] is not None else bz   # measured around the object
        if result["yaw"] is not None:       # rectangular top (block): fingers parallel to its sides
            grasp_R = down_rotation(result["yaw"])
        if not arm.pre_grasp(result["position"], grasp_R, table_z=table_z):
            return False
        
        # arm.close_gripper()
        # held = arm.holding()
        # Phase 3 - Lift up (also when the grasp missed: the gripper must leave the object's surroundings)
        # arm.lift_up([x, y, arm.TRAVEL_Z], grasp_R)
        # if not held:
        #     print("   nothing in the gripper")
        #     return False
        # # Phase 4 - Place
        # return arm.place([bx, by, release_z], bin_R)
